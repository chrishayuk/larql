//! The stepped run every attention statement shares: the prompt (and a greedy continuation) through the
//! session's decode steps with head records, a cache-row capture and cache-row interventions armed — the
//! `vindex3 observe` loop, minus the run record.

use std::collections::{BTreeMap, BTreeSet};

use larql_vindex::format::vindex3::opplan::exec::intervene::{CarrierCapture, InterventionPlan};
use larql_vindex::format::vindex3::opplan::exec::intervene_heads::{
    HeadCapture, HeadInterventionPlan,
};
use larql_vindex::format::vindex3::opplan::exec::intervene_rows::{
    CacheRowAddress, CacheRowCapture,
};
use larql_vindex::format::vindex3::opplan::exec::observe::{
    leaving, AttentionHeadRecord, CarrierWriteRecord, StepEvent, StepObserver, SublayerSite,
};
use larql_vindex::format::vindex3::opplan::exec::observe_heads::HeadWrite;

use super::bound::Bound;
use super::readers::{head_writes, lens, HeadBuffer};
use crate::error::LqlError;
use crate::executor::vindex3::{confirm_patched_weights_ran, execution_overrides, v3_continuation};

/// Which head records a run keeps: every head of a layer at a position.
#[derive(Debug, Clone, Default)]
pub(super) enum Keep {
    #[default]
    Nothing,
    /// These `(layer, position)` pairs.
    At(BTreeSet<(usize, usize)>),
    /// Every layer, at positions `from..`.
    From(usize),
}

impl Keep {
    fn wants(&self, layer: usize, position: usize) -> bool {
        match self {
            Keep::Nothing => false,
            Keep::At(pairs) => pairs.contains(&(layer, position)),
            Keep::From(start) => position >= *start,
        }
    }
}

/// What a run arms.
#[derive(Default)]
pub(super) struct RunSpec {
    pub(super) keep: Keep,
    pub(super) capture: Vec<CacheRowAddress>,
    /// Query heads' mixed values (`ctx_h`) to keep, by `(layer, head, position)`.
    pub(super) head_capture: Vec<(usize, usize, usize)>,
    /// Positions whose residual stream is kept: the embedding and every sublayer write.
    pub(super) residual_at: BTreeSet<usize>,
    /// Residuals to keep as they leave a site, by `(layer, site, position)`: `observe --capture`.
    pub(super) carrier_capture: Vec<(usize, SublayerSite, usize)>,
    pub(super) plan: HeadInterventionPlan,
    /// Residual replacements: `observe --intervene` carrier entries.
    pub(super) carriers: InterventionPlan,
    /// How many tokens to continue greedily after the prompt.
    pub(super) generate: usize,
    /// Tokens the continuation stops before.
    pub(super) stops: std::collections::HashSet<u32>,
    /// Keep the log-probability of each prompt position's actual next token.
    pub(super) next_token_logprobs: bool,
    /// `SCORE`: keep the log-probability of `score_targets[d]` at prompt position `d`.
    pub(super) score_targets: Vec<u32>,
    /// Read the logit lens after every layer at this position (`LENS`).
    pub(super) lens_at: Option<usize>,
    /// Positions whose attention writes are decomposed into query heads' shares (`attention.head_write`).
    pub(super) head_writes_at: BTreeSet<usize>,
}

/// One head's distribution at one position: `weights[i]` is the weight on source `source_start + i`.
#[derive(Debug, Clone)]
pub(super) struct HeadWeights {
    pub(super) source_start: usize,
    pub(super) weights: Vec<f32>,
}

impl HeadWeights {
    /// The weight on `source`; zero where the head could not read it.
    pub(super) fn on(&self, source: usize) -> f32 {
        source
            .checked_sub(self.source_start)
            .and_then(|i| self.weights.get(i))
            .copied()
            .unwrap_or(0.0)
    }

    /// The `top` sources by weight, heaviest first, ties keeping the earlier source.
    pub(super) fn top(&self, top: usize) -> Vec<(usize, f32)> {
        let mut sources: Vec<(usize, f32)> = self
            .weights
            .iter()
            .enumerate()
            .map(|(i, w)| (self.source_start + i, *w))
            .collect();
        sources.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        sources.truncate(top);
        sources
    }
}

/// Fixed-edge executions summed over a run: one per (edged head, position), with what each did not compute.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(super) struct EdgeTally {
    pub(super) fired: usize,
    /// Head-positions where a rule ran the head dense instead.
    pub(super) dense_fallbacks: usize,
    pub(super) sources_read: usize,
    pub(super) keys_not_scored: usize,
    pub(super) q_rows_skipped: usize,
    pub(super) k_rows_skipped: usize,
}

impl EdgeTally {
    fn add(&mut self, f: &larql_vindex::format::vindex3::opplan::exec::fixed_edge::EdgeFiring) {
        if f.dense_fallback {
            self.dense_fallbacks += 1;
            return;
        }
        self.fired += 1;
        self.sources_read += f.sources_read;
        self.keys_not_scored += f.keys_not_scored;
        self.q_rows_skipped += f.q_rows_skipped;
        self.k_rows_skipped += f.k_rows_skipped;
    }

    /// The `interventions.edges` record: `declared` and `fired` like every sibling entry, then what the firings skipped.
    pub(super) fn json(&self, declared: usize) -> serde_json::Value {
        serde_json::json!({
            "declared": declared,
            "fired": self.fired,
            "dense_fallbacks": self.dense_fallbacks,
            "sources_read": self.sources_read,
            "keys_not_scored": self.keys_not_scored,
            "q_rows_skipped": self.q_rows_skipped,
            "k_rows_skipped": self.k_rows_skipped,
        })
    }
}

/// What a run produced.
pub(super) struct RunOutcome {
    /// The logits at the prompt's last position.
    pub(super) prompt_logits: Vec<f32>,
    pub(super) generated: Vec<u32>,
    /// By `(layer, query head, position)`.
    pub(super) heads: BTreeMap<(usize, usize, usize), HeadWeights>,
    pub(super) captured: CacheRowCapture,
    /// `next_logprobs[d]`: log p(prompt[d + 1]) at position `d`, when asked for.
    pub(super) next_logprobs: Vec<f64>,
    /// `scores[d]`: log p(score_targets[d]) at position `d`, when asked for.
    pub(super) scores: Vec<f64>,
    /// Cache-row interventions that fired.
    pub(super) fired: usize,
    pub(super) head_captured: HeadCapture,
    /// Head (`ctx_h`) interventions that fired.
    pub(super) head_fired: usize,
    /// Heads executed as fixed edges, and the work they skipped (GRAPH-EDGE-1).
    pub(super) edges: EdgeTally,
    pub(super) residual: Residuals,
    pub(super) carrier_captured: CarrierCapture,
    /// Residual replacements that fired.
    pub(super) carrier_fired: usize,
    /// The lens at `lens_at`: `(layer, logits)`, in layer order.
    pub(super) lens: Vec<(usize, Vec<f32>)>,
    /// The decomposed attention writes at `head_writes_at`, by `(layer, position)`.
    pub(super) head_writes: BTreeMap<(usize, usize), HeadWrite>,
}

/// One sublayer write at one position, as the executor reported it.
#[derive(Debug, Clone)]
pub(super) struct Write {
    /// The residual after the write.
    pub(super) after: Vec<f32>,
    /// What the write added.
    pub(super) delta: Vec<f32>,
    /// The scale the executor applies to the whole residual after this write, where the program declares one.
    pub(super) layer_scale: Option<f32>,
    /// The residual once the block's own norm has replaced it, where the program's norms act on the residual.
    pub(super) normalised: Option<Vec<f32>>,
    /// What the layer's read of a per-token input stream adds after this write, where the program has one.
    pub(super) layer_input: Option<Vec<f32>>,
}

impl Write {
    /// What the next operation reads: `after`, normalised and scaled where the program does either.
    pub(super) fn leaving(&self) -> Vec<f32> {
        let residual = self.normalised.as_ref().unwrap_or(&self.after);
        leaving(residual, self.layer_input.as_deref(), self.layer_scale).into_owned()
    }
}

/// The residual stream a run kept at its `residual_at` positions.
#[derive(Debug, Clone, Default)]
pub(super) struct Residuals {
    /// What entered the first layer, by position.
    pub(super) embedding: BTreeMap<usize, Vec<f32>>,
    /// By `(layer, site, position)`.
    pub(super) writes: BTreeMap<(usize, SublayerSite, usize), Write>,
}

/// The observer: keeps the head records asked for and feeds the capture.
struct Tap<'a> {
    keep: &'a Keep,
    capture_at: &'a BTreeSet<(usize, usize)>,
    capture: &'a mut CacheRowCapture,
    heads: &'a mut BTreeMap<(usize, usize, usize), HeadWeights>,
    head_capture: &'a mut HeadCapture,
    /// The `(layer, position)` pairs `head_capture` wants.
    head_capture_at: &'a BTreeSet<(usize, usize)>,
    residual_at: &'a BTreeSet<usize>,
    residual: &'a mut Residuals,
    carrier_capture: &'a mut CarrierCapture,
    head_buffer: &'a mut HeadBuffer,
}

impl StepObserver for Tap<'_> {
    fn event(&mut self, _event: StepEvent) {}

    fn entering_carrier(&mut self, position: usize, values: &[f32]) {
        if self.residual_at.contains(&position) {
            self.residual.embedding.insert(position, values.to_vec());
        }
    }

    fn carrier_write(&mut self, record: CarrierWriteRecord<'_>) {
        self.carrier_capture.carrier_write(record);
        if self.residual_at.contains(&record.position) {
            self.residual.writes.insert(
                (record.layer, record.site, record.position),
                Write {
                    after: record.after.to_vec(),
                    delta: record.delta.to_vec(),
                    layer_scale: record.layer_scale,
                    normalised: record.normalised.map(<[f32]>::to_vec),
                    layer_input: record.layer_input.map(<[f32]>::to_vec),
                },
            );
        }
    }

    fn wants_attention_heads(&self) -> bool {
        !matches!(self.keep, Keep::Nothing)
            || !self.capture_at.is_empty()
            || !self.head_capture_at.is_empty()
            || !self.head_buffer.at.is_empty()
    }

    fn wants_attention_heads_at(&self, layer: usize, position: usize) -> bool {
        self.keep.wants(layer, position)
            || self.capture_at.contains(&(layer, position))
            || self.head_capture_at.contains(&(layer, position))
            || self.head_buffer.at.contains(&position)
    }

    fn attention_head(&mut self, layer: usize, record: AttentionHeadRecord<'_>) {
        self.head_capture.observe(layer, &record);
        self.head_buffer.keep(layer, &record);
        if self.capture_at.contains(&(layer, record.position)) {
            self.capture.observe(layer, &record);
        }
        if self.keep.wants(layer, record.position) {
            self.heads.insert(
                (layer, record.head, record.position),
                HeadWeights {
                    source_start: record.source_start,
                    weights: record.weights.to_vec(),
                },
            );
        }
    }
}

/// Log-softmax of `logits` at `id`, in f64 over every logit.
pub(super) fn logprob(logits: &[f32], id: u32) -> f64 {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let log_sum = logits
        .iter()
        .map(|&v| (f64::from(v) - f64::from(max)).exp())
        .sum::<f64>()
        .ln()
        + f64::from(max);
    logits
        .get(id as usize)
        .map_or(f64::NEG_INFINITY, |&v| f64::from(v) - log_sum)
}

/// The greedy choice; ties keep the first index, as `vindex3 observe` does.
fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, &v) in logits.iter().enumerate() {
        if v > logits[best] {
            best = i;
        }
    }
    u32::try_from(best).unwrap_or(u32::MAX)
}

impl Bound<'_> {
    /// Step `ids` through a fresh decode session over the session's effective program, then continue greedily.
    pub(super) fn run(&self, ids: &[u32], spec: &RunSpec) -> Result<RunOutcome, LqlError> {
        let continuation = v3_continuation(self.runtime)?;
        let overrides = execution_overrides(self.runtime, self.overlay)?;
        let mut session = match &overrides {
            Some(overrides) => self.runtime.session_overlaid(overrides, &continuation),
            None => self.runtime.session(&continuation),
        }
        .map_err(|e| LqlError::exec("v3 session failed", e))?;
        confirm_patched_weights_ran(overrides.as_ref())?;

        let mut capture = CacheRowCapture::at(spec.capture.iter().copied());
        let capture_at: BTreeSet<(usize, usize)> =
            spec.capture.iter().map(|&(_, l, _, p)| (l, p)).collect();
        let mut heads = BTreeMap::new();
        let mut head_capture = HeadCapture::at(spec.head_capture.iter().copied());
        let head_capture_at: BTreeSet<(usize, usize)> =
            spec.head_capture.iter().map(|&(l, _, p)| (l, p)).collect();
        let mut residual = Residuals::default();
        // The readers read the stream they decompose or lens: keep it at their positions too.
        let residual_at: BTreeSet<usize> = spec
            .residual_at
            .iter()
            .copied()
            .chain(spec.lens_at)
            .chain(spec.head_writes_at.iter().copied())
            .collect();
        let mut head_buffer = HeadBuffer {
            at: spec.head_writes_at.clone(),
            ..HeadBuffer::default()
        };
        let mut carrier_capture = CarrierCapture::at(spec.carrier_capture.iter().copied());
        let mut carrier_fired = 0usize;
        let mut next_logprobs = Vec::new();
        let mut scores = Vec::new();
        let mut fired = 0usize;
        let mut head_fired = 0usize;
        let mut edges = EdgeTally::default();
        let mut step = |token: u32,
                        capture: &mut CacheRowCapture,
                        heads: &mut BTreeMap<_, _>,
                        head_capture: &mut HeadCapture,
                        residual: &mut Residuals,
                        carrier_capture: &mut CarrierCapture,
                        head_buffer: &mut HeadBuffer|
         -> Result<Vec<f32>, LqlError> {
            let mut tap = Tap {
                keep: &spec.keep,
                capture_at: &capture_at,
                capture,
                heads,
                head_capture,
                head_capture_at: &head_capture_at,
                residual_at: &residual_at,
                residual,
                carrier_capture,
                head_buffer,
            };
            let out = session
                .step_intervened(token, &mut tap, &spec.carriers, &spec.plan)
                .map_err(|e| LqlError::exec("v3 step failed", e))?;
            carrier_fired += out.firings.len();
            fired += out.cache_row_firings.len();
            head_fired += out.head_firings.len();
            for f in &out.edge_firings {
                edges.add(f);
            }
            out.logits
                .ok_or_else(|| LqlError::Execution("the component carries no output head".into()))
        };

        let mut logits = Vec::new();
        for (position, &token) in ids.iter().enumerate() {
            logits = step(
                token,
                &mut capture,
                &mut heads,
                &mut head_capture,
                &mut residual,
                &mut carrier_capture,
                &mut head_buffer,
            )?;
            if let Some(&target) = spec.score_targets.get(position) {
                scores.push(logprob(&logits, target));
            }
            if spec.next_token_logprobs {
                if let Some(&next) = ids.get(position + 1) {
                    next_logprobs.push(logprob(&logits, next));
                }
            }
        }
        let prompt_logits = logits.clone();
        let mut generated = Vec::with_capacity(spec.generate);
        for n in 0..spec.generate {
            let next = argmax(&logits);
            if spec.stops.contains(&next) {
                break;
            }
            generated.push(next);
            if n + 1 < spec.generate {
                logits = step(
                    next,
                    &mut capture,
                    &mut heads,
                    &mut head_capture,
                    &mut residual,
                    &mut carrier_capture,
                    &mut head_buffer,
                )?;
            }
        }
        let lens = match spec.lens_at {
            Some(position) => lens(session.operands(), session.backend(), &residual, position)?,
            None => Vec::new(),
        };
        let head_writes = if head_buffer.at.is_empty() {
            BTreeMap::new()
        } else {
            head_writes(
                session.operands(),
                self.runtime.plan(),
                session.backend(),
                &head_buffer,
                &residual,
            )?
        };
        Ok(RunOutcome {
            prompt_logits,
            generated,
            heads,
            captured: capture,
            next_logprobs,
            scores,
            fired,
            head_captured: head_capture,
            head_fired,
            edges,
            residual,
            carrier_captured: carrier_capture,
            carrier_fired,
            lens,
            head_writes,
        })
    }
}
