//! Gemma 1 architecture.
//!
//! The Gemma embedding scale, GELU-tanh FFN and `1 + w` norm weights on a
//! Llama-shaped block: two norms per layer, no QK norm, no post-norms and no
//! sliding window. It is not Gemma 2 with fields missing — Gemma 2's extra
//! norms have no tensors here, and naming them asked the forward pass to
//! normalise four times with weights that do not exist.

use crate::config::{Activation, ModelArchitecture, ModelConfig};

pub struct Gemma1Arch {
    config: ModelConfig,
}

impl Gemma1Arch {
    pub fn from_config(config: ModelConfig) -> Self {
        Self { config }
    }
}

use crate::config::architecture_prelude::*;

/// The `hidden_act` the first Gemma releases shipped with. Google's own
/// implementation runs `gelu(approximate="tanh")`, and `transformers` calls
/// this "a legacy value of the official releases" that is "meant to target
/// the tanh approximation" (`GemmaConfig.__post_init__`, since 2026-09;
/// 4.39 to 4.45 ignored the key to the same effect). Some releases in
/// between, 5.5 among them, run the exact form instead.
const GEMMA1_LEGACY_TANH_WORD: &str = "gelu";

impl ArchitectureCore for Gemma1Arch {
    fn family(&self) -> &str {
        "gemma"
    }

    fn config(&self) -> &ModelConfig {
        &self.config
    }
}

impl TensorKeys for Gemma1Arch {
    /// Gemma 1's second norm is the pre-FFN norm in the Llama position, which
    /// is named by `post_attention_layernorm_key`.
    fn pre_feedforward_layernorm_key(&self, _layer: usize) -> Option<String> {
        None
    }

    fn post_feedforward_layernorm_key(&self, _layer: usize) -> Option<String> {
        None
    }
}

impl Norms for Gemma1Arch {
    fn norm_weight_offset(&self) -> f32 {
        1.0
    }
}

impl FeedForward for Gemma1Arch {
    fn activation(&self) -> Activation {
        Activation::GeluTanh
    }

    fn legacy_activation_word(&self) -> Option<&str> {
        self.config
            .hidden_act
            .as_deref()
            .filter(|word| *word == GEMMA1_LEGACY_TANH_WORD)
    }
}

impl Embeddings for Gemma1Arch {
    fn embed_scale(&self) -> Option<f32> {
        Some((self.config.hidden_size as f32).sqrt())
    }
}

impl Position for Gemma1Arch {}
impl Attention for Gemma1Arch {}
impl LatentAttention for Gemma1Arch {}
impl ModelArchitecture for Gemma1Arch {}
