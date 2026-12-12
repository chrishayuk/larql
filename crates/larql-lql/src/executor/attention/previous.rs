//! `PREVIOUS TOKEN <prompt> [AT POSITION <n>] [TOP <n>]`: how much each head attends from a token to the one
//! just before it — the heads that could write "what came before me" into a position (Olsson et al. 2022 name
//! them previous-token heads; this measures them rather than assuming them).

use std::collections::BTreeSet;

use super::bound::{check_position, Bound};
use super::runner::{Keep, RunOutcome, RunSpec};
use crate::ast::Prompt;
use crate::error::LqlError;
use crate::executor::Session;

/// How many heads `PREVIOUS TOKEN` lists unless `TOP` says.
const DEFAULT_HEADS: usize = 10;
/// The first position scored. At position 1 the previous token is position 0, where attention-sink heads put
/// their weight whatever the token, so position 1 would credit a sink head as a previous-token head.
const FIRST_SCORED: usize = 2;

/// Every head's mean weight from each `d` in `positions` to `d − 1`, highest first; ties keep layer and head
/// order.
pub(super) fn scores(
    outcome: &RunOutcome,
    positions: &BTreeSet<usize>,
) -> Vec<(usize, usize, f64)> {
    let mut by_head: std::collections::BTreeMap<(usize, usize), (f64, usize)> = Default::default();
    for (&(layer, head, position), weights) in &outcome.heads {
        if positions.contains(&position) {
            let entry = by_head.entry((layer, head)).or_default();
            entry.0 += f64::from(weights.on(position - 1));
            entry.1 += 1;
        }
    }
    let mut scores: Vec<(usize, usize, f64)> = by_head
        .into_iter()
        .map(|((layer, head), (sum, n))| (layer, head, sum / n as f64))
        .collect();
    scores.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
    scores
}

impl Session {
    pub(crate) fn exec_previous_token(
        &self,
        prompt: &Prompt,
        position: Option<usize>,
        top: Option<u32>,
    ) -> Result<Vec<String>, LqlError> {
        let bound: Bound<'_> = self.v3_bound("PREVIOUS TOKEN")?;
        let ids = self.prompt_ids(&bound, prompt)?;
        let (keep, scored, header) = match position {
            Some(n) => {
                check_position(n, ids.len())?;
                if n == 0 {
                    return Err(LqlError::Execution(
                        "position 0 has no previous token".into(),
                    ));
                }
                let layers = bound.runtime.plan().layers.len();
                (
                    Keep::At((0..layers).map(|l| (l, n)).collect()),
                    BTreeSet::from([n]),
                    format!(
                        "attention from {n} {} to {} {}",
                        bound.label(ids[n]),
                        n - 1,
                        bound.label(ids[n - 1])
                    ),
                )
            }
            None => {
                if ids.len() <= FIRST_SCORED {
                    return Err(LqlError::Execution(format!(
                        "the prompt has {} tokens; a previous-token score needs at least {} (positions {FIRST_SCORED} \
                         on are scored, as position 1's previous token is where sink heads look)",
                        ids.len(),
                        FIRST_SCORED + 1
                    )));
                }
                (
                    Keep::From(FIRST_SCORED),
                    (FIRST_SCORED..ids.len()).collect(),
                    format!(
                        "previous-token score (mean attention from each position d in {FIRST_SCORED}-{} to d-1)",
                        ids.len() - 1
                    ),
                )
            }
        };
        let spec = RunSpec {
            keep,
            ..RunSpec::default()
        };
        let outcome = bound.run(&ids, &spec)?;
        let scores = scores(&outcome, &scored);
        if scores.is_empty() {
            return Err(LqlError::Execution(
                "no softmax attention head recorded a distribution, so there is nothing to score"
                    .into(),
            ));
        }
        let name = match prompt {
            Prompt::Named(name) => name.as_str(),
            Prompt::Text(_) | Prompt::Tokens(_) => "the prompt",
        };
        let top = top.map_or(DEFAULT_HEADS, |t| t as usize);
        let first = scored.iter().next().copied();
        let last = scored.iter().next_back().copied();
        self.reports.put(serde_json::json!({
            "prompt": bound.prompt_json(prompt, &ids),
            "position": position,
            "scored_positions": [first, last],
            "heads": scores.iter().take(top).map(|&(layer, head, score)| serde_json::json!({
                "head": format!("L{layer}H{head}"), "layer": layer, "index": head, "score": score,
            })).collect::<Vec<_>>(),
        }));
        let mut out = vec![format!(
            "{name}: {} tokens; {header}, top {} of {} heads:",
            ids.len(),
            top.min(scores.len()),
            scores.len()
        )];
        for (layer, head, score) in scores.into_iter().take(top) {
            out.push(format!("  {:<7}{score:.3}", format!("L{layer}H{head}")));
        }
        Ok(out)
    }
}
