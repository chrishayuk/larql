//! BLOOM architecture (`BloomForCausalLM`, BigScience, 2022).
//!
//! Read from `transformers.models.bloom.modeling_bloom`:
//!
//! - **ALiBi**: no position reaches the residual stream and nothing is
//!   rotated; each head's scores lose `slope` per position of distance
//!   ([`crate::config::alibi_slope`]). No config key says so.
//! - **An embedding LayerNorm** (`word_embeddings_layernorm`), with a weight
//!   and a bias, between the token table and the first block.
//! - **Q, K, V fused inside each head**, as GPT-NeoX's: `query_key_value` is
//!   viewed `(heads, 3, head_dim)`.
//! - **A sequential pre-norm block** with LayerNorm and a bias on every
//!   projection. `apply_residual_connection_post_layernorm` would add each
//!   branch to its norm's output instead of the carrier; the plan refuses
//!   `true`.
//! - **GELU's tanh approximation** (`bloom_gelu_forward`), which no key
//!   states, in an MLP of `4 * hidden_size`, which no key states either.

use crate::config::{
    Activation, ActivationDeclaration, EmbeddingNorm, FfnType, FusedOrder, FusedProjection,
    ModelArchitecture, ModelConfig, NormType, PositionPolicy, SourceLayout,
};

pub struct BloomArch {
    config: ModelConfig,
}

impl BloomArch {
    pub fn from_config(config: ModelConfig) -> Self {
        Self { config }
    }
}

use crate::config::architecture_prelude::*;

impl ArchitectureCore for BloomArch {
    fn family(&self) -> &str {
        "bloom"
    }

    fn config(&self) -> &ModelConfig {
        &self.config
    }
}

const BLOOM_SOURCE_LAYOUT: SourceLayout = SourceLayout {
    input_major: &[],
    fused: &[FusedProjection {
        module: "self_attention.query_key_value",
        parts: &["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
        order: FusedOrder::PerHead,
    }],
    buffers: &[],
};

impl TensorKeys for BloomArch {
    fn source_layout(&self) -> SourceLayout {
        BLOOM_SOURCE_LAYOUT
    }
}

impl Norms for BloomArch {
    fn norm_type(&self) -> NormType {
        NormType::LayerNorm
    }

    /// `nn.LayerNorm` with its default affine bias, at every site.
    fn norm_bias(&self) -> Option<bool> {
        Some(true)
    }

    /// `BloomConfig`: `layer_norm_epsilon=1e-5`.
    fn default_norm_eps(&self) -> f32 {
        crate::defaults::DEFAULT_NORM_EPS_1E5
    }

    /// `word_embeddings_layernorm`, at the same epsilon as every other norm.
    fn embedding_norm(&self) -> Option<EmbeddingNorm> {
        Some(EmbeddingNorm {
            kind: NormType::LayerNorm,
            eps: self.pre_norm_spec().eps,
            affine: true,
        })
    }
}

impl Position for BloomArch {
    fn position_policy_for_layer(&self, _layer: usize) -> PositionPolicy {
        PositionPolicy::Alibi
    }
}

impl Attention for BloomArch {
    /// `query_key_value` and `dense` are biased `nn.Linear`s.
    fn attention_bias(&self) -> Option<bool> {
        Some(true)
    }
}

impl FeedForward for BloomArch {
    fn activation_declaration(&self) -> ActivationDeclaration {
        ActivationDeclaration::Nonlinearity(Activation::GeluTanh)
    }

    fn ffn_type(&self) -> FfnType {
        FfnType::Standard
    }

    /// `dense_h_to_4h` and `dense_4h_to_h` are biased `nn.Linear`s.
    fn ffn_bias(&self) -> Option<bool> {
        Some(true)
    }
}

impl LatentAttention for BloomArch {}
impl Embeddings for BloomArch {}
impl ModelArchitecture for BloomArch {}
