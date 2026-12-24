//! `INFER <prompt> … [PROBE (…)] [WATCH <h> [TOP n]] [WITH <edit>, …]`: the prompt stepped through the decode
//! session, read at its last position.

use super::bound::{check_position, Bound, HeadSpace};
use super::carriers::at_layer;
use super::inspect::{recorded, sources_line};
use super::runner::{logprob, Keep, RunSpec};
use larql_vindex::format::vindex3::opplan::exec::observe_lens::readout_of;
use serde_json::{json, Value};

use crate::ast::{InferAnalysis, Prompt};
use crate::error::LqlError;
use crate::executor::vindex3::{declared_stops, knn_not_applied_note, top_k_probs};
use crate::executor::Session;

/// How many sources `WATCH` lists unless its `TOP` says.
const DEFAULT_WATCH_SOURCES: usize = 4;

/// How the KNN note names this path.
const STEPPED: &str = "a stepped INFER (PROBE, WATCH, SCORE, WITH, TOKENS, or --json)";

/// One stepped run: its text, its JSON run record, and the prompt's record with its last position.
type InferRun = (Vec<String>, Value, (Value, Value));

impl Session {
    /// `INFER` with analysis clauses, or with a prompt that is token ids. A `RESIDUAL` edit whose capture holds
    /// several layers sweeps them: one run per layer, each printed under its layer.
    pub(crate) fn exec_infer_stepped(
        &self,
        prompt: &Prompt,
        top: Option<u32>,
        generate: Option<u32>,
        analysis: &InferAnalysis,
    ) -> Result<Vec<String>, LqlError> {
        let Some((index, layers)) = self.sweep_layers(&analysis.edits)? else {
            let (out, run, head) = self.infer_run(prompt, top, generate, analysis)?;
            self.reports.put(json!({
                "prompt": head.0, "position": head.1, "sweep": null, "runs": [run],
            }));
            return Ok(out);
        };
        let shown: Vec<String> = layers.iter().map(usize::to_string).collect();
        let mut out = vec![format!(
            "sweep: one run per layer, the residual replaced at layer {}",
            shown.join(", ")
        )];
        let mut runs = Vec::new();
        let mut head = (Value::Null, Value::Null);
        for &layer in &layers {
            let at = InferAnalysis {
                edits: at_layer(&analysis.edits, index, layer),
                ..analysis.clone()
            };
            out.push(format!("layer {layer}:"));
            let (lines, mut run, prompt_head) = self.infer_run(prompt, top, generate, &at)?;
            out.extend(lines.into_iter().map(|line| format!("  {line}")));
            run["layer"] = json!(layer);
            runs.push(run);
            head = prompt_head;
        }
        let edit = match &analysis.edits[index] {
            crate::ast::Edit::Residual(r) => json!(r.capture),
            _ => Value::Null,
        };
        self.reports.put(json!({
            "prompt": head.0, "position": head.1,
            "sweep": {"edit": edit, "layers": layers}, "runs": runs,
        }));
        Ok(out)
    }

    /// One stepped `INFER` run: its text, its JSON run record, and the prompt's record and last position.
    fn infer_run(
        &self,
        prompt: &Prompt,
        top: Option<u32>,
        generate: Option<u32>,
        analysis: &InferAnalysis,
    ) -> Result<InferRun, LqlError> {
        let bound: Bound<'_> =
            self.v3_bound("INFER with PROBE, WATCH, SCORE, WITH or a token prompt")?;
        let ids = self.prompt_ids(&bound, prompt)?;
        let last = ids.len() - 1;
        let mut probes = analysis
            .probes
            .iter()
            .map(|text| Ok((text.clone(), bound.single_token(text)?)))
            .collect::<Result<Vec<_>, LqlError>>()?;
        for &id in &analysis.probe_ids {
            if bound.vocab().is_some_and(|vocab| id as usize >= vocab) {
                return Err(LqlError::Execution(format!(
                    "PROBE TOKENS names token {id}, outside the vocabulary of {}",
                    bound.vocab().unwrap_or_default()
                )));
            }
            probes.push((bound.decoded(id).unwrap_or_else(|| format!("#{id}")), id));
        }
        if let Some(watch) = &analysis.watch {
            for &head in &watch.heads {
                bound.check_head(head, HeadSpace::Query)?;
            }
            if let Some(source) = watch.source {
                check_position(source, ids.len())?;
            }
        }
        let generate = generate.map_or(0, |n| n as usize);
        // The last generated token is chosen, never stepped.
        let steps = ids.len() + generate.saturating_sub(1);
        let (plan, mut out) = self.edit_plan(&bound, &analysis.edits, ids.len(), steps)?;
        let declared = plan.heads.cache_rows().declared();
        let heads_declared = plan.heads.declared();
        let edges_declared = plan.heads.edges().edges().len();
        let residuals_declared = plan.carriers.declared();
        let keep = match &analysis.watch {
            Some(watch) => Keep::At(watch.heads.iter().map(|h| (h.layer, last)).collect()),
            None => Keep::Nothing,
        };
        let stops = match generate {
            0 => None,
            _ => Some(declared_stops(self.v3_path()?)?),
        };
        let score_targets = score_targets(&bound, analysis, &ids)?;
        let spec = RunSpec {
            keep,
            score_targets: score_targets.clone(),
            plan: plan.heads,
            carriers: plan.carriers,
            generate,
            stops: stops
                .as_ref()
                .map(|stops| stops.eos.eos_token_ids.clone())
                .unwrap_or_default(),
            ..RunSpec::default()
        };
        let outcome = bound.run(&ids, &spec)?;
        let probe_ids: Vec<u32> = probes.iter().map(|(_, id)| *id).collect();
        let (standings, best) = readout_of(
            &outcome.prompt_logits,
            &probe_ids,
            top.map_or(0, |k| k as usize),
        )
        .map_err(|e| LqlError::exec("readout", e))?;
        let mut watched = Vec::new();

        if let Some(k) = top {
            out.push(format!(
                "Predictions at position {last} (VINDEX3 program, stepped):"
            ));
            for (i, (id, p)) in top_k_probs(&outcome.prompt_logits, k as usize)
                .into_iter()
                .enumerate()
            {
                out.push(format!(
                    "  {:2}. {:20} ({:.2}%)  [id {id}]",
                    i + 1,
                    bound.label(id),
                    p * 100.0
                ));
            }
        }
        if !probes.is_empty() {
            let shown: Vec<String> = probes
                .iter()
                .map(|(text, id)| {
                    format!(
                        "p({text:?}) {:.3}",
                        logprob(&outcome.prompt_logits, *id).exp()
                    )
                })
                .collect();
            out.push(shown.join("   "));
        }
        if let Some(watch) = &analysis.watch {
            let top = watch.top.map_or(DEFAULT_WATCH_SOURCES, |t| t as usize);
            for &head in &watch.heads {
                let weights = recorded(&outcome.heads, head, last)?;
                watched.push(json!({
                    "head": head.to_string(), "layer": head.layer, "index": head.head,
                    "weights": (0..=last).map(|s| f64::from(weights.on(s))).collect::<Vec<_>>(),
                }));
                let read = match watch.source {
                    Some(source) => format!(
                        "on {source} {} {:.3}",
                        bound.label(ids[source]),
                        weights.on(source)
                    ),
                    None => sources_line(&bound, &ids, weights, top),
                };
                out.push(format!(
                    "{head} from {last} {}:  {read}",
                    bound.label(ids[last])
                ));
            }
        }
        if declared > 0 {
            out.push(format!(
                "cache-row interventions: {declared} declared, {} fired",
                outcome.fired
            ));
        }
        if residuals_declared > 0 {
            out.push(format!(
                "residual interventions: {residuals_declared} declared, {} fired",
                outcome.carrier_fired
            ));
        }
        if heads_declared > 0 {
            out.push(format!(
                "head interventions: {heads_declared} declared, fired at {} head-position(s)",
                outcome.head_fired
            ));
        }
        if edges_declared > 0 {
            let e = outcome.edges;
            out.push(format!(
                "edges: {edges_declared} declared, executed at {} head-position(s), dense at {}; skipped {} query \
                 rows, {} key rows, {} key scores; read {} value rows",
                e.fired,
                e.dense_fallbacks,
                e.q_rows_skipped,
                e.k_rows_skipped,
                e.keys_not_scored,
                e.sources_read
            ));
        }
        let score = analysis.score.as_ref().map(|_| {
            let bits = mean_bits(&outcome.scores);
            out.push(format!(
                "score: {} position(s), mean {bits:.4} bits",
                outcome.scores.len()
            ));
            json!({"targets": score_targets, "logprobs": outcome.scores, "bits": bits})
        });
        if !outcome.generated.is_empty() {
            out.push(format!("generated: {}", bound.text(&outcome.generated)));
        }
        // The JSON record carries what the text says: a reader of either must know the answer is not the one
        // plain INFER gives.
        let notes: Vec<String> = stops
            .and_then(|stops| stops.note)
            .into_iter()
            .chain(knn_not_applied_note(bound.overlay, STEPPED))
            .collect();
        out.extend(notes.iter().cloned());
        let run = json!({
            "layer": null,
            "notes": notes,
            "top": best.iter().map(|(id, lp)| {
                let mut t = bound.token_json(*id);
                t["logprob"] = json!(lp);
                t
            }).collect::<Vec<_>>(),
            "probes": probes.iter().zip(&standings).map(|((text, id), s)| {
                let mut t = bound.token_json(*id);
                t["text"] = json!(text);
                t["logprob"] = json!(s.logprob);
                t["rank"] = json!(s.rank);
                t
            }).collect::<Vec<_>>(),
            "watch": watched,
            "score": score,
            "interventions": {
                "cache_rows": {"declared": declared, "fired": outcome.fired},
                "residual": {"declared": residuals_declared, "fired": outcome.carrier_fired},
                "heads": {"declared": heads_declared, "fired": outcome.head_fired},
                "edges": outcome.edges.json(edges_declared),
            },
            "generated": outcome.generated.iter().map(|&id| bound.token_json(id)).collect::<Vec<_>>(),
        });
        Ok((out, run, (bound.prompt_json(prompt, &ids), json!(last))))
    }
}

/// What `SCORE` scores position `d` on: `TARGETS`' `d`-th id, or the prompt's own token `d + 1`.
fn score_targets(
    bound: &Bound<'_>,
    analysis: &InferAnalysis,
    ids: &[u32],
) -> Result<Vec<u32>, LqlError> {
    let Some(score) = &analysis.score else {
        return Ok(Vec::new());
    };
    if score.targets.is_empty() {
        return Ok(ids[1..].to_vec());
    }
    if score.targets.len() > ids.len() {
        return Err(LqlError::Execution(format!(
            "SCORE TARGETS names {} targets for a prompt of {} positions; one target per position at most",
            score.targets.len(),
            ids.len()
        )));
    }
    if let Some(vocab) = bound.vocab() {
        if let Some(bad) = score.targets.iter().find(|&&t| t as usize >= vocab) {
            return Err(LqlError::Execution(format!(
                "SCORE TARGETS names token {bad}, outside the vocabulary of {vocab}"
            )));
        }
    }
    Ok(score.targets.clone())
}

/// The mean of `-log2 p` over the scored positions; zero when none was scored.
fn mean_bits(logprobs: &[f64]) -> f64 {
    if logprobs.is_empty() {
        return 0.0;
    }
    -logprobs.iter().sum::<f64>() / (logprobs.len() as f64 * std::f64::consts::LN_2)
}
