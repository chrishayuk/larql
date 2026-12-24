//! Norm weights are required, not optional: a layer run without one computes a
//! different model and nothing downstream can tell.

use crate::config::FinalNorm;
use crate::detect::ModelError;
use crate::weights::ModelWeights;

/// How many missing names a refusal spells out before counting.
const MAX_NAMES_IN_REFUSAL: usize = 5;

impl ModelWeights {
    /// Check that every norm weight the architecture declares was loaded.
    ///
    /// `skipped` is the filter the load ran with; a norm it left out on purpose
    /// is not missing. Only layers whose query projection is loaded are held to
    /// it: a partial load (one shard's layers, or no attention) runs none of
    /// the others.
    pub fn require_declared_norms(&self, skipped: &dyn Fn(&str) -> bool) -> Result<(), ModelError> {
        let arch = &*self.arch;
        let mut required: Vec<String> = (0..self.num_layers)
            .filter(|&layer| self.tensors.contains_key(&arch.attn_q_key(layer)))
            .flat_map(|layer| {
                let mut keys = self.block_norm_keys(layer);
                keys.extend(self.per_layer_input_norm_key(layer));
                keys
            })
            .collect();
        if !required.is_empty() && arch.block_form().final_norm == FinalNorm::Present {
            required.push(arch.final_norm_key().to_string());
        }
        let missing: Vec<String> = required
            .into_iter()
            .filter(|key| !self.vectors.contains_key(key) && !skipped(key))
            .collect();
        if missing.is_empty() {
            return Ok(());
        }
        let listed = missing[..missing.len().min(MAX_NAMES_IN_REFUSAL)].join(", ");
        Err(ModelError::Parse(format!(
            "{} norm weight(s) the {} architecture names are missing from the checkpoint \
             ({listed}{}). Running without them would compute a different model",
            missing.len(),
            arch.family(),
            if missing.len() > MAX_NAMES_IN_REFUSAL {
                ", …"
            } else {
                ""
            },
        )))
    }

    /// The norm on block `layer`'s per-layer embedding contribution, when the
    /// checkpoint has that branch.
    fn per_layer_input_norm_key(&self, layer: usize) -> Option<String> {
        let gate = self.arch.per_layer_input_gate_key(layer)?;
        self.tensors
            .contains_key(&gate)
            .then(|| self.arch.post_per_layer_input_norm_key(layer))
            .flatten()
    }

    /// The norms block `layer` applies.
    fn block_norm_keys(&self, layer: usize) -> Vec<String> {
        let arch = &*self.arch;
        let input = arch.input_layernorm_key(layer);
        let post_attention = arch.post_attention_layernorm_key(layer);
        let post_ffn = arch.post_feedforward_layernorm_key(layer);
        if arch.has_post_norms() {
            return [
                Some(input),
                Some(post_attention),
                arch.pre_feedforward_layernorm_key(layer),
                post_ffn,
            ]
            .into_iter()
            .flatten()
            .collect();
        }
        // A post-norm stack (OLMo-2, EXAONE-4) has no input norm. No config
        // key says so; the tensors do.
        let loaded = |key: &String| self.vectors.contains_key(key);
        match post_ffn.filter(loaded) {
            Some(post_ffn) if !loaded(&input) => vec![post_attention, post_ffn],
            _ => vec![input, post_attention],
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::test_fixtures::{
        make_gemma3_test_weights, make_synthetic_e2b_like_weights, make_test_weights,
    };

    const KEEP_ALL: &dyn Fn(&str) -> bool = &|_| false;

    #[test]
    fn complete_weights_pass() {
        make_test_weights()
            .require_declared_norms(KEEP_ALL)
            .unwrap();
        make_gemma3_test_weights()
            .require_declared_norms(KEEP_ALL)
            .unwrap();
    }

    #[test]
    fn each_missing_norm_is_reported_by_name() {
        let arch = make_gemma3_test_weights().arch;
        for key in [
            arch.input_layernorm_key(1),
            arch.post_attention_layernorm_key(1),
            arch.pre_feedforward_layernorm_key(1).unwrap(),
            arch.post_feedforward_layernorm_key(1).unwrap(),
            arch.final_norm_key().to_string(),
        ] {
            let mut weights = make_gemma3_test_weights();
            weights.vectors.remove(&key).expect("the fixture has it");
            let err = weights.require_declared_norms(KEEP_ALL).unwrap_err();
            assert!(err.to_string().contains(&key), "{err}");
            weights.require_declared_norms(&|k| k == key).unwrap();
        }
    }

    /// A family that declares no final norm is not held to one; its block
    /// norms still are.
    #[test]
    fn a_family_without_a_final_norm_needs_none() {
        let mut weights = make_test_weights();
        let projection = weights.tensors[&weights.arch.attn_q_key(0)].clone();
        weights.arch = crate::detect::detect_from_json(&serde_json::json!({
            "model_type": "openai-gpt", "n_embd": weights.hidden_size, "n_head": 2,
            "n_layer": weights.num_layers, "n_positions": 32,
        }));
        weights.vectors.clear();
        for layer in 0..weights.num_layers {
            weights
                .tensors
                .insert(weights.arch.attn_q_key(layer), projection.clone());
            for key in [
                weights.arch.input_layernorm_key(layer),
                weights.arch.post_attention_layernorm_key(layer),
            ] {
                weights.vectors.insert(key, vec![1.0; weights.hidden_size]);
            }
        }
        weights.require_declared_norms(KEEP_ALL).unwrap();
        let key = weights.arch.post_attention_layernorm_key(0);
        weights.vectors.remove(&key).expect("just inserted");
        weights.require_declared_norms(KEEP_ALL).unwrap_err();
    }

    #[test]
    fn the_per_layer_embedding_norm_is_required_with_its_branch() {
        let mut weights = make_synthetic_e2b_like_weights();
        weights.require_declared_norms(KEEP_ALL).unwrap();
        let key = weights.arch.post_per_layer_input_norm_key(0).unwrap();
        weights.vectors.remove(&key).expect("the fixture has it");
        let err = weights.require_declared_norms(KEEP_ALL).unwrap_err();
        assert!(err.to_string().contains(&key), "{err}");

        let gate = weights.arch.per_layer_input_gate_key(0).unwrap();
        weights.tensors.remove(&gate);
        weights.require_declared_norms(KEEP_ALL).unwrap();
    }

    #[test]
    fn a_long_list_is_cut() {
        let mut weights = make_gemma3_test_weights();
        weights.vectors.clear();
        let err = weights.require_declared_norms(KEEP_ALL).unwrap_err();
        assert!(err.to_string().contains('…'), "{err}");
    }

    #[test]
    fn a_layer_without_attention_weights_is_not_held_to_its_norms() {
        let mut weights = make_test_weights();
        weights.tensors.clear();
        weights.vectors.clear();
        weights.require_declared_norms(KEEP_ALL).unwrap();
    }

    #[test]
    fn a_post_norm_stack_needs_no_input_norm() {
        let mut weights = make_test_weights();
        for layer in 0..weights.num_layers {
            let input = weights.arch.input_layernorm_key(layer);
            let norm = weights.vectors.remove(&input).unwrap();
            let post_ffn = weights.arch.post_feedforward_layernorm_key(layer).unwrap();
            weights.vectors.insert(post_ffn, norm);
        }
        weights.require_declared_norms(KEEP_ALL).unwrap();
        let post_attention = weights.arch.post_attention_layernorm_key(0);
        weights.vectors.remove(&post_attention);
        weights.require_declared_norms(KEEP_ALL).unwrap_err();
    }
}
