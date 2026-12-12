//! `ATTENTION <prompt> HEAD … [AT POSITION n] [TOP n] [WITH …]`: where heads look from one position.

use std::collections::BTreeSet;

use super::bound::{check_position, Bound, HeadSpace};
use super::runner::{HeadWeights, Keep, RunSpec};
use crate::ast::{Edit, HeadRef, Prompt};
use crate::error::LqlError;
use crate::executor::Session;

/// How many sources `ATTENTION` lists unless `TOP` says.
pub(super) const DEFAULT_SOURCES: usize = 5;

impl Session {
    pub(crate) fn exec_attention(
        &self,
        prompt: &Prompt,
        heads: &[HeadRef],
        position: Option<usize>,
        top: Option<u32>,
        edits: &[Edit],
    ) -> Result<Vec<String>, LqlError> {
        let bound = self.v3_bound("ATTENTION")?;
        let ids = self.prompt_ids(&bound, prompt)?;
        let position = position.unwrap_or(ids.len() - 1);
        check_position(position, ids.len())?;
        for &head in heads {
            bound.check_head(head, HeadSpace::Query)?;
        }
        if let Some((_, layers)) = self.sweep_layers(edits)? {
            return Err(LqlError::Execution(format!(
                "ATTENTION replaces a residual at one layer, and this capture holds {} layers; name one \
                 with RESIDUAL <capture> LAYER <n>, or sweep with INFER",
                layers.len()
            )));
        }
        let (plan, mut out) = self.edit_plan(&bound, edits, ids.len(), ids.len())?;
        let keep: BTreeSet<(usize, usize)> = heads.iter().map(|h| (h.layer, position)).collect();
        let spec = RunSpec {
            keep: Keep::At(keep),
            plan: plan.heads,
            carriers: plan.carriers,
            ..RunSpec::default()
        };
        let outcome = bound.run(&ids, &spec)?;
        let top = top.map_or(DEFAULT_SOURCES, |t| t as usize);
        for &head in heads {
            let weights = recorded(&outcome.heads, head, position)?;
            out.push(format!(
                "{head} at position {position} {}, top {} of {} sources:",
                bound.label(ids[position]),
                top.min(weights.weights.len()),
                weights.weights.len()
            ));
            for (source, weight) in weights.top(top) {
                out.push(format!(
                    "  {source:>5}  {:<20} {weight:.3}",
                    bound.label(ids[source])
                ));
            }
        }
        Ok(out)
    }
}

/// The record of `head` at `position`, or the refusal: a head that recorded nothing there.
pub(super) fn recorded(
    heads: &std::collections::BTreeMap<(usize, usize, usize), HeadWeights>,
    head: HeadRef,
    position: usize,
) -> Result<&HeadWeights, LqlError> {
    heads
        .get(&(head.layer, head.head, position))
        .ok_or_else(|| {
            LqlError::Execution(format!(
                "{head} recorded no attention at position {position}: the backend served no head record there"
            ))
        })
}

/// One line of where a head looks: `5 " snake" 0.688 | 0 "<|endoftext|>" 0.270`.
pub(super) fn sources_line(
    bound: &Bound<'_>,
    ids: &[u32],
    weights: &HeadWeights,
    top: usize,
) -> String {
    weights
        .top(top)
        .into_iter()
        .map(|(source, weight)| {
            let label = ids
                .get(source)
                .map_or_else(|| "?".to_string(), |&id| bound.label(id));
            format!("{source} {label} {weight:.3}")
        })
        .collect::<Vec<_>>()
        .join(" | ")
}
