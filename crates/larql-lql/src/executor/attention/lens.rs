//! `LENS <prompt> [AT POSITION <n>] [LAYERS …] [PROBE (…)] [TOP <k>]`: what the model would predict from one
//! position's residual stream after each layer — the layer output through the image's own final norm and output
//! head, `vindex3 observe --lens-tokens`'s head pass (V3-LENS-1, method `head-v1`). The last layer's row is the
//! run's own logits at that position.

use larql_vindex::format::vindex3::opplan::exec::observe_lens::{readout_of, LENS_METHOD};
use serde_json::{json, Value};

use super::bound::{check_position, Bound};
use super::runner::RunSpec;
use crate::ast::{LayerSelection, Prompt};
use crate::error::LqlError;
use crate::executor::Session;

/// How many top tokens a row lists unless `TOP` says.
const DEFAULT_LENS_TOP: usize = 5;

impl Session {
    pub(crate) fn exec_lens(
        &self,
        prompt: &Prompt,
        position: Option<usize>,
        layers: &LayerSelection,
        probes: &[String],
        top: Option<u32>,
    ) -> Result<Vec<String>, LqlError> {
        let bound: Bound<'_> = self.v3_bound("LENS")?;
        let ids = self.prompt_ids(&bound, prompt)?;
        let at = position.unwrap_or(ids.len() - 1);
        check_position(at, ids.len())?;
        let count = bound.runtime.plan().layers.len();
        let layers = layers.resolve(count);
        if let Some(&bad) = layers.iter().find(|&&l| l >= count) {
            return Err(LqlError::Execution(format!(
                "layer {bad}: the program has {count} layers (0-{})",
                count.saturating_sub(1)
            )));
        }
        let probes: Vec<(String, u32)> = probes
            .iter()
            .map(|text| Ok((text.clone(), bound.single_token(text)?)))
            .collect::<Result<_, LqlError>>()?;
        let probe_ids: Vec<u32> = probes.iter().map(|(_, id)| *id).collect();
        let top = top.map_or(DEFAULT_LENS_TOP, |t| t as usize);
        // Attention is causal, so nothing after `at` can change the stream there: the run stops at `at`.
        let ids = &ids[..=at];
        let spec = RunSpec {
            lens_at: Some(at),
            ..RunSpec::default()
        };
        let outcome = bound.run(ids, &spec)?;
        if outcome.lens.is_empty() {
            return Err(LqlError::Execution(
                "the program reported no single-stream layer output, so there is nothing to read"
                    .into(),
            ));
        }
        // A program without a final norm reads the residual straight through the head.
        let read_through = match bound.runtime.plan().final_norm {
            Some(_) => "final norm + output head",
            None => "output head",
        };
        let mut out = vec![format!(
            "lens at {at} {} ({read_through}, {LENS_METHOD}):",
            bound.label(ids[at])
        )];
        let mut rows: Vec<Value> = Vec::new();
        for (layer, logits) in &outcome.lens {
            if !layers.contains(layer) {
                continue;
            }
            let (standings, best) = readout_of(logits, &probe_ids, top)
                .map_err(|e| LqlError::exec("lens readout", e))?;
            let mut line = format!("  L{layer:<3}");
            for (id, lp) in &best {
                line.push_str(&format!("  {} {:.3}", bound.label(*id), lp.exp()));
            }
            for ((text, _), s) in probes.iter().zip(&standings) {
                line.push_str(&format!(
                    "  | {text:?} p {:.4} rank {}",
                    s.logprob.exp(),
                    s.rank
                ));
            }
            out.push(line);
            rows.push(json!({
                "layer": layer,
                "site": "residual",
                "probes": standings.iter().map(|s| json!({"id": s.id, "logprob": s.logprob, "rank": s.rank})).collect::<Vec<_>>(),
                "top": best.iter().map(|(id, lp)| {
                    let mut t = bound.token_json(*id);
                    t["logprob"] = json!(lp);
                    t
                }).collect::<Vec<_>>(),
            }));
        }
        self.reports.put(json!({
            "prompt": bound.prompt_json(prompt, ids),
            "position": at,
            "method": LENS_METHOD,
            "probes": probes.iter().map(|(text, id)| {
                let mut t = bound.token_json(*id);
                t["text"] = json!(text);
                t
            }).collect::<Vec<_>>(),
            "rows": rows,
        }));
        Ok(out)
    }
}
