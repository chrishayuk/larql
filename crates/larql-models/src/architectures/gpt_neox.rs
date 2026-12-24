//! GPT-NeoX architecture (`GPTNeoXForCausalLM`, EleutherAI; the Pythia
//! suite).
//!
//! Read from `transformers.models.gpt_neox.modeling_gpt_neox`:
//!
//! - **Parallel residual** (`use_parallel_residual`, default `true`):
//!   `h = x + attn(input_layernorm(x)) + mlp(post_attention_layernorm(x))`.
//!   Both branches read the carrier that entered the layer, so
//!   `post_attention_layernorm` is the FFN's own pre-norm. Declared
//!   `false`, the block is the ordinary sequential one.
//! - **Q, K, V fused inside each head**: `query_key_value` is viewed
//!   `(heads, 3 * head_dim)` before it is chunked, so its output axis runs
//!   `q0 k0 v0 q1 k1 v1 …` — GPT-2's shape, a different order.
//! - **Partial rotary** (`rotary_pct`, default 0.25; `rotary_emb_base`):
//!   the leading `rotary_pct * head_dim` dimensions rotate, at frequencies
//!   over that width.
//! - **Exact GELU**, a biased non-gated MLP, LayerNorm with bias, a final
//!   norm, and an untied unbiased head (`embed_out`).

use crate::config::{
    Activation, ActivationDeclaration, BlockForm, BufferKind, FfnType, FusedOrder, FusedProjection,
    ModelArchitecture, ModelConfig, NonParameterBuffer, NormType, SourceLayout, SublayerOrder,
};

/// `GPTNeoXConfig`: `rotary_pct=0.25`.
const DEFAULT_ROTARY_FRACTION: f64 = 0.25;

pub struct GptNeoxArch {
    config: ModelConfig,
}

impl GptNeoxArch {
    pub fn from_config(mut config: ModelConfig) -> Self {
        // A silent config runs the class default, which is a PARTIAL
        // rotary; left unset it would resolve to a full one.
        config
            .partial_rotary_factor
            .get_or_insert(DEFAULT_ROTARY_FRACTION);
        Self { config }
    }
}

use crate::config::architecture_prelude::*;

impl ArchitectureCore for GptNeoxArch {
    fn family(&self) -> &str {
        "gpt_neox"
    }

    fn config(&self) -> &ModelConfig {
        &self.config
    }
}

const GPT_NEOX_MASK_BUFFER_REASON: &str =
    "registered causal-mask buffer, not a parameter: the attention's declared causal span \
     reproduces it";
const GPT_NEOX_ROTARY_BUFFER_REASON: &str =
    "registered rotary-frequency buffer, not a parameter: the declared base and rotary fraction \
     reproduce it";

const GPT_NEOX_SOURCE_LAYOUT: SourceLayout = SourceLayout {
    input_major: &[],
    fused: &[FusedProjection {
        module: "attention.query_key_value",
        parts: &["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
        order: FusedOrder::PerHead,
    }],
    buffers: &[
        NonParameterBuffer {
            suffix: "attention.bias",
            kind: BufferKind::CausalMask,
            reason: GPT_NEOX_MASK_BUFFER_REASON,
        },
        NonParameterBuffer {
            suffix: "attention.masked_bias",
            kind: BufferKind::MaskFill,
            reason: GPT_NEOX_MASK_BUFFER_REASON,
        },
        NonParameterBuffer {
            suffix: "attention.rotary_emb.inv_freq",
            kind: BufferKind::RotaryFrequencies,
            reason: GPT_NEOX_ROTARY_BUFFER_REASON,
        },
    ],
};

impl TensorKeys for GptNeoxArch {
    fn source_layout(&self) -> SourceLayout {
        GPT_NEOX_SOURCE_LAYOUT
    }

    /// `GPTNeoXConfig`: `tie_word_embeddings=False`, so a silent config
    /// with no `embed_out` has lost its head rather than tied it.
    fn output_head_reuses_embedding(&self) -> bool {
        self.config().tie_word_embeddings == Some(true)
    }
}

impl Norms for GptNeoxArch {
    fn norm_type(&self) -> NormType {
        NormType::LayerNorm
    }

    /// `nn.LayerNorm` with its default affine bias, at every site.
    fn norm_bias(&self) -> Option<bool> {
        Some(true)
    }

    /// `GPTNeoXConfig`: `layer_norm_eps=1e-5`.
    fn default_norm_eps(&self) -> f32 {
        crate::defaults::DEFAULT_NORM_EPS_1E5
    }

    /// `GPTNeoXConfig`: `use_parallel_residual=True`.
    fn block_form(&self) -> BlockForm {
        BlockForm {
            order: match self.config().use_parallel_residual {
                Some(false) => SublayerOrder::Sequential,
                Some(true) | None => SublayerOrder::Parallel,
            },
            ..BlockForm::default()
        }
    }
}

impl Position for GptNeoxArch {}

impl Attention for GptNeoxArch {
    /// `GPTNeoXConfig`: `attention_bias=True` covers `query_key_value` and
    /// `dense`.
    fn attention_bias(&self) -> Option<bool> {
        self.config().attention_bias.or(Some(true))
    }
}

impl FeedForward for GptNeoxArch {
    /// The checkpoint's `hidden_act` when it states one; a silent config
    /// runs `GPTNeoXConfig`'s default, the exact GELU.
    fn activation_declaration(&self) -> ActivationDeclaration {
        match self.config().hidden_act.as_deref() {
            None => ActivationDeclaration::Nonlinearity(Activation::Gelu),
            declared => ActivationDeclaration::judge(declared),
        }
    }

    fn ffn_type(&self) -> FfnType {
        FfnType::Standard
    }

    /// `dense_h_to_4h` and `dense_4h_to_h` are biased `nn.Linear`s.
    fn ffn_bias(&self) -> Option<bool> {
        Some(true)
    }
}

impl LatentAttention for GptNeoxArch {}
impl Embeddings for GptNeoxArch {}
impl ModelArchitecture for GptNeoxArch {}
