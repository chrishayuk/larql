//! GGUF metadata → the `config.json` the architecture parser reads.

use crate::config::{LAYER_TYPE_FULL_ATTENTION, LAYER_TYPE_SLIDING_ATTENTION};
use crate::detect::{find_gguf_architecture, gguf_model_type};

use super::constants::*;
use super::rope::{declared_rope_scaling, undeclarable_rope_scaling};
use super::types::{GgufFile, GgufValue};

impl GgufFile {
    /// Build a config.json-equivalent from GGUF metadata for architecture detection.
    ///
    /// The flat mapping here is shared by every family; anything a family's
    /// export needs beyond it comes from that family's registry row
    /// ([`crate::detect::GgufTranslation`]).
    pub fn to_config_json(&self) -> serde_json::Value {
        let arch = self.architecture();
        let family = find_gguf_architecture(arch);

        let hidden_size = self.arch_u32(GGUF_EMBEDDING_LENGTH);
        let num_heads = self.arch_u32(GGUF_ATTENTION_HEAD_COUNT);
        let num_kv_heads = self.arch_u32(GGUF_ATTENTION_HEAD_COUNT_KV);
        let head_dim = match self.arch_u32(GGUF_ATTENTION_KEY_LENGTH) {
            0 => hidden_size.checked_div(num_heads).unwrap_or(0),
            key_length => key_length,
        };
        let num_kv_heads = if num_kv_heads > 0 {
            num_kv_heads
        } else {
            num_heads
        };

        // intermediate_size: prefer the global `feed_forward_length`. For
        // MoE-only models (DeepSeek-V4 family) the global key is omitted,
        // so we fall back to the per-expert size. The HF config exposes
        // `intermediate_size` as a single number even on MoE archs because
        // per-expert and per-layer FFNs share that dim in every
        // llama.cpp-supported architecture.
        let intermediate_size = match self.arch_u32(GGUF_FEED_FORWARD_LENGTH) {
            0 => self.arch_u32(GGUF_EXPERT_FEED_FORWARD_LENGTH),
            global => global,
        };
        let mut config = serde_json::json!({
            HF_MODEL_TYPE: gguf_model_type(arch),
            HF_HIDDEN_SIZE: hidden_size,
            HF_NUM_HIDDEN_LAYERS: self.arch_u32(GGUF_BLOCK_COUNT),
            HF_INTERMEDIATE_SIZE: intermediate_size,
            HF_NUM_ATTENTION_HEADS: num_heads,
            HF_NUM_KEY_VALUE_HEADS: num_kv_heads,
            HF_HEAD_DIM: head_dim,
        });

        if let Some(rope_base) = self.arch_f64(GGUF_ROPE_FREQ_BASE) {
            config[HF_ROPE_THETA] = serde_json::json!(rope_base);
        }
        if let Some(vocab_size) = self.arch_u32_opt(GGUF_VOCAB_SIZE).filter(|&v| v > 0) {
            config[HF_VOCAB_SIZE] = serde_json::json!(vocab_size);
        }

        for (gguf_key, hf_key) in GGUF_TO_HF_COUNTS {
            match self.arch_u32(gguf_key) {
                0 => {}
                value => config[*hf_key] = serde_json::json!(value),
            }
        }
        for (gguf_key, hf_key) in GGUF_TO_HF_FLOATS {
            if let Some(value) = self.arch_f64(gguf_key) {
                config[*hf_key] = serde_json::json!(value);
            }
        }
        self.write_sliding_schedule(&mut config);
        match declared_rope_scaling(self) {
            Ok(Some(scaling)) => config[HF_ROPE_SCALING] = scaling,
            Ok(None) => {}
            // Loading refuses this file outright; here the declaration is
            // carried as written so config validation can refuse it.
            Err(_) => config[HF_ROPE_SCALING] = undeclarable_rope_scaling(self),
        }

        if let Some(hook) = family.and_then(|entry| entry.gguf.config) {
            hook(self, &mut config);
        }

        // Norm epsilon: llama.cpp writes the RMS key for RMSNorm families and
        // the plain one for LayerNorm families. Absent → detect_from_json
        // falls back to the family's default.
        if let Some(eps) = self.arch_f64(GGUF_LAYER_NORM_RMS_EPS) {
            config["rms_norm_eps"] = serde_json::json!(eps);
        } else if let Some(eps) = self.arch_f64(GGUF_LAYER_NORM_EPS) {
            config["layer_norm_epsilon"] = serde_json::json!(eps);
        }

        // ── MLA fields (DeepSeek-V2/V3 family, e.g. Kimi K2) ─────────────────
        // The HF config exposes `q_lora_rank` / `kv_lora_rank` /
        // `qk_nope_head_dim` / `qk_rope_head_dim` / `v_head_dim`. llama.cpp
        // emits the equivalent fields under the `{arch}.attention.*` and
        // `{arch}.rope.dimension_count` namespace; we surface them here so
        // the existing parser → `ModelConfig` path picks them up and MLA
        // absorption (PR #96) fires for GGUF-sourced inputs.
        //
        // For per-head dims we prefer the `_mla` variants when present —
        // those carry the pre-absorption (DeepSeek-V3 standard) split that
        // `mla_absorb::absorb()` operates on. The non-`_mla` keys can hold
        // post-absorption / "effective" widths (576/512 on Kimi K2.6) which
        // are too large to feed back into the absorption math.
        if let Some(q_lora) = self
            .arch_u32_opt(GGUF_ATTENTION_Q_LORA_RANK)
            .filter(|&v| v > 0)
        {
            config["q_lora_rank"] = serde_json::json!(q_lora);
        }
        if let Some(kv_lora) = self
            .arch_u32_opt(GGUF_ATTENTION_KV_LORA_RANK)
            .filter(|&v| v > 0)
        {
            config["kv_lora_rank"] = serde_json::json!(kv_lora);
        }
        let qk_rope = self
            .arch_u32_opt(GGUF_ROPE_DIMENSION_COUNT)
            .filter(|&v| v > 0);
        if let Some(rope) = qk_rope {
            config["qk_rope_head_dim"] = serde_json::json!(rope);
        }
        // qk_head_dim total: prefer key_length_mla, fall back to key_length.
        let key_length_mla = self
            .arch_u32_opt(GGUF_ATTENTION_KEY_LENGTH_MLA)
            .filter(|&v| v > 0);
        let key_length = self
            .arch_u32_opt(GGUF_ATTENTION_KEY_LENGTH)
            .filter(|&v| v > 0);
        let qk_head_dim = key_length_mla.or(key_length);
        if let (Some(qk_total), Some(rope)) = (qk_head_dim, qk_rope) {
            if qk_total > rope {
                config["qk_nope_head_dim"] = serde_json::json!(qk_total - rope);
            }
        }
        // v_head_dim: prefer value_length_mla, fall back to value_length.
        let v_head = self
            .arch_u32_opt(GGUF_ATTENTION_VALUE_LENGTH_MLA)
            .filter(|&v| v > 0)
            .or_else(|| {
                self.arch_u32_opt(GGUF_ATTENTION_VALUE_LENGTH)
                    .filter(|&v| v > 0)
            });
        if let Some(v) = v_head {
            config["v_head_dim"] = serde_json::json!(v);
        }

        config
    }

    /// Which layers slide: a per-layer flag array, or a period.
    fn write_sliding_schedule(&self, config: &mut serde_json::Value) {
        match self.arch_value(GGUF_SLIDING_WINDOW_PATTERN) {
            Some(GgufValue::Array(layers)) => {
                let layer_types: Vec<&str> = layers
                    .iter()
                    .map(|slides| match slides {
                        GgufValue::Bool(true) => LAYER_TYPE_SLIDING_ATTENTION,
                        _ => LAYER_TYPE_FULL_ATTENTION,
                    })
                    .collect();
                config[HF_LAYER_TYPES] = serde_json::json!(layer_types);
            }
            Some(period) => {
                if let Some(period) = period.as_u32().filter(|&p| p > 0) {
                    config[HF_SLIDING_WINDOW_PATTERN] = serde_json::json!(period);
                }
            }
            None => {}
        }
    }
}
