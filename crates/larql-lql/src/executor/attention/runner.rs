//! The stepped run every attention statement shares: the prompt (and a greedy continuation) through the
//! session's decode steps with head records, a cache-row capture and cache-row interventions armed — the
//! `vindex3 observe` loop, minus the run record.

use std::collections::{BTreeMap, BTreeSet};

use larql_vindex::format::vindex3::opplan::exec::intervene::InterventionPlan;
use larql_vindex::format::vindex3::opplan::exec::intervene_heads::HeadInterventionPlan;
use larql_vindex::format::vindex3::opplan::exec::intervene_rows::{
    CacheRowAddress, CacheRowCapture,
};
use larql_vindex::format::vindex3::opplan::exec::observe::{
    AttentionHeadRecord, StepEvent, StepObserver,
};

use super::bound::Bound;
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
    pub(super) plan: HeadInterventionPlan,
    /// How many tokens to continue greedily after the prompt.
    pub(super) generate: usize,
    /// Keep the log-probability of each prompt position's actual next token.
    pub(super) next_token_logprobs: bool,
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
    /// Cache-row interventions that fired.
    pub(super) fired: usize,
}

/// The observer: keeps the head records asked for and feeds the capture.
struct Tap<'a> {
    keep: &'a Keep,
    capture_at: &'a BTreeSet<(usize, usize)>,
    capture: &'a mut CacheRowCapture,
    heads: &'a mut BTreeMap<(usize, usize, usize), HeadWeights>,
}

impl StepObserver for Tap<'_> {
    fn event(&mut self, _event: StepEvent) {}

    fn wants_attention_heads(&self) -> bool {
        !matches!(self.keep, Keep::Nothing) || !self.capture_at.is_empty()
    }

    fn wants_attention_heads_at(&self, layer: usize, position: usize) -> bool {
        self.keep.wants(layer, position) || self.capture_at.contains(&(layer, position))
    }

    fn attention_head(&mut self, layer: usize, record: AttentionHeadRecord<'_>) {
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
        let mut next_logprobs = Vec::new();
        let mut fired = 0usize;
        let none = InterventionPlan::none();
        let mut step = |token: u32,
                        capture: &mut CacheRowCapture,
                        heads: &mut BTreeMap<_, _>|
         -> Result<Vec<f32>, LqlError> {
            let mut tap = Tap {
                keep: &spec.keep,
                capture_at: &capture_at,
                capture,
                heads,
            };
            let out = session
                .step_intervened(token, &mut tap, &none, &spec.plan)
                .map_err(|e| LqlError::exec("v3 step failed", e))?;
            fired += out.cache_row_firings.len();
            out.logits
                .ok_or_else(|| LqlError::Execution("the component carries no output head".into()))
        };

        let mut logits = Vec::new();
        for (position, &token) in ids.iter().enumerate() {
            logits = step(token, &mut capture, &mut heads)?;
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
            generated.push(next);
            if n + 1 < spec.generate {
                logits = step(next, &mut capture, &mut heads)?;
            }
        }
        Ok(RunOutcome {
            prompt_logits,
            generated,
            heads,
            captured: capture,
            next_logprobs,
            fired,
        })
    }
}
