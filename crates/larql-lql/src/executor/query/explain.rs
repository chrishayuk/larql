//! `EXPLAIN WALK` — verbose walk trace for a prompt.

use crate::ast::{LayerBand, Range};
use crate::error::LqlError;
use crate::executor::helpers::{layers_in, token_query};
use crate::executor::Session;

use super::infer_trace::band_to_layer_range;
use super::select::EDGES_WALK_TOP_K;

/// Features listed per layer without `TOP`, and with `VERBOSE`.
const DEFAULT_FEATURES: usize = 5;
const VERBOSE_FEATURES: usize = 10;

impl Session {
    pub(crate) fn exec_explain(
        &self,
        prompt: &str,
        layers: Option<&Range>,
        band: Option<LayerBand>,
        verbose: bool,
        top: Option<u32>,
        relations_only: bool,
    ) -> Result<Vec<String>, LqlError> {
        let ctx = self.browse()?;

        let (embed, embed_scale) = ctx.embeddings()?;
        let tokenizer = larql_vindex::load_vindex_tokenizer(ctx.path)
            .map_err(|e| LqlError::exec("failed to load tokenizer", e))?;

        let token_ids = ctx.encode_prompt(&tokenizer, prompt)?;

        if token_ids.is_empty() {
            return Err(LqlError::Execution("empty prompt".into()));
        }

        let last_tok = *token_ids.last().unwrap();
        let query = token_query(&embed, embed_scale, last_tok)?;

        let mut walk_layers = layers_in(ctx.source.loaded_layers(), layers);
        if let Some((first, last)) = band_to_layer_range(band, &ctx.bands) {
            walk_layers.retain(|layer| (first..=last).contains(layer));
        }

        let shown = match top {
            Some(top) => top as usize,
            None if verbose => VERBOSE_FEATURES,
            None => DEFAULT_FEATURES,
        };
        // RELATIONS ONLY drops hits after the walk, so it walks wider to still
        // fill the count with labelled ones.
        let walked = if relations_only {
            shown.max(EDGES_WALK_TOP_K)
        } else {
            shown
        };
        let trace = ctx.source.walk(&query, &walk_layers, walked);
        let classifier = self.relation_classifier();
        let labelled = |layer: usize, feature: usize| {
            classifier
                .and_then(|rc| rc.label_for_feature(layer, feature))
                .is_some_and(|label| !label.is_empty())
        };

        let mut out = Vec::new();
        for (layer, hits) in &trace.layers {
            let kept = hits
                .iter()
                .filter(|hit| !relations_only || labelled(*layer, hit.feature));
            for hit in kept.take(shown) {
                let down_count = if verbose { 5 } else { 3 };
                let down_tokens: String = hit
                    .meta
                    .top_k
                    .iter()
                    .take(down_count)
                    .map(|t| t.token.clone())
                    .collect::<Vec<_>>()
                    .join(", ");

                out.push(format!(
                    "L{}: F{} → {} (gate={:.1}, down=[{}])",
                    layer, hit.feature, hit.meta.top_token, hit.gate_score, down_tokens
                ));
            }
        }

        Ok(out)
    }
}
