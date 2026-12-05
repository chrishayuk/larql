//! `INFER <prompt> … [PROBE (…)] [WATCH <h> [TOP n]] [WITH <edit>, …]`: the prompt stepped through the decode
//! session, read at its last position.

use std::collections::BTreeSet;

use super::bound::{Bound, HeadSpace};
use super::inspect::{recorded, sources_line};
use super::runner::{logprob, Keep, RunSpec};
use crate::ast::{InferAnalysis, Prompt};
use crate::error::LqlError;
use crate::executor::vindex3::top_k_probs;
use crate::executor::Session;

/// How many sources `WATCH` lists unless its `TOP` says.
const DEFAULT_WATCH_SOURCES: usize = 4;

impl Session {
    /// `INFER` with analysis clauses, or with a prompt that is token ids.
    pub(crate) fn exec_infer_stepped(
        &self,
        prompt: &Prompt,
        top: Option<u32>,
        generate: Option<u32>,
        analysis: &InferAnalysis,
    ) -> Result<Vec<String>, LqlError> {
        let bound: Bound<'_> = self.v3_bound("INFER with PROBE, WATCH, WITH or a token prompt")?;
        let ids = self.prompt_ids(&bound, prompt)?;
        let last = ids.len() - 1;
        let probes = analysis
            .probes
            .iter()
            .map(|text| Ok((text, bound.single_token(text)?)))
            .collect::<Result<Vec<_>, LqlError>>()?;
        if let Some(watch) = &analysis.watch {
            bound.check_head(watch.head, HeadSpace::Query)?;
        }
        let (plan, mut out) = self.edit_plan(&bound, &analysis.edits, ids.len())?;
        let declared = plan.cache_rows().declared();
        let keep = match &analysis.watch {
            Some(watch) => Keep::At(BTreeSet::from([(watch.head.layer, last)])),
            None => Keep::Nothing,
        };
        let spec = RunSpec {
            keep,
            plan,
            generate: generate.map_or(0, |n| n as usize),
            ..RunSpec::default()
        };
        let outcome = bound.run(&ids, &spec)?;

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
            let weights = recorded(&outcome.heads, watch.head, last)?;
            let top = watch.top.map_or(DEFAULT_WATCH_SOURCES, |t| t as usize);
            out.push(format!(
                "{} from {last} {}:  {}",
                watch.head,
                bound.label(ids[last]),
                sources_line(&bound, &ids, weights, top)
            ));
        }
        if declared > 0 {
            out.push(format!(
                "cache-row interventions: {declared} declared, {} fired",
                outcome.fired
            ));
        }
        if !outcome.generated.is_empty() {
            out.push(format!("generated: {}", bound.text(&outcome.generated)));
        }
        Ok(out)
    }
}
