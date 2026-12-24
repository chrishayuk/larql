//! GPT-J architecture (`GPTJForCausalLM`, EleutherAI, 2021).
//!
//! Read from `transformers.models.gptj.modeling_gptj`:
//!
//! - **A parallel block with one norm**: `h = x + attn(ln_1(x)) +
//!   mlp(ln_1(x))`. There is no second norm to load; both branches read the
//!   same normalised carrier.
//! - **An interleaved partial rotary**: the first `rotary_dim` dimensions of
//!   each head rotate in ADJACENT pairs `(2i, 2i + 1)`
//!   (`rotate_every_two`), at frequencies over `rotary_dim` and a fixed
//!   base of 10 000. No key states the pairing or the base.
//! - **Separate unbiased Q, K, V and output projections**, a biased
//!   non-gated MLP (`fc_in`, `fc_out`) and LayerNorm with bias.
//! - **An untied output head WITH a bias.**
//!
//! `GPTJConfig` stores whatever keys a checkpoint declares; the model reads
//! a fixed few. [`GPTJ_UNREAD_KEYS`] are the common ones it never reads.

use crate::config::{
    Activation, ActivationDeclaration, BlockForm, BufferKind, FfnType, ModelArchitecture,
    ModelConfig, NonParameterBuffer, NormType, PositionPolicy, SourceLayout, SublayerOrder,
};
use crate::defaults::ROPE_BASE_DEFAULT;

use super::gpt2::GPT2_MASK_BUFFER_REASON;

/// `GPTJConfig`: `rotary_dim=64`.
const DEFAULT_ROTARY_DIM: usize = 64;

/// Keys a GPT-J config may carry and `modeling_gptj` never reads. The
/// activation is `activation_function` alone and the FFN width `n_inner`
/// alone (`4 * n_embd` when null), so a `hidden_act` or
/// `intermediate_size` beside them describes nothing that runs; the scores
/// are divided by `sqrt(head_dim)` whatever `scale_attn_weights` says.
pub const GPTJ_UNREAD_KEYS: &[&str] = &[
    "hidden_act",
    "intermediate_size",
    "scale_attn_weights",
    "attention_probs_dropout_prob",
    "hidden_dropout_prob",
    "is_decoder",
    "type_vocab_size",
];

pub struct GptJArch {
    config: ModelConfig,
}

impl GptJArch {
    pub fn from_config(config: ModelConfig) -> Self {
        Self { config }
    }
}

use crate::config::architecture_prelude::*;

impl ArchitectureCore for GptJArch {
    fn family(&self) -> &str {
        "gptj"
    }

    fn config(&self) -> &ModelConfig {
        &self.config
    }
}

const GPTJ_SOURCE_LAYOUT: SourceLayout = SourceLayout {
    input_major: &[],
    fused: &[],
    buffers: &[
        NonParameterBuffer {
            suffix: "attn.bias",
            kind: BufferKind::CausalMask,
            reason: GPT2_MASK_BUFFER_REASON,
        },
        NonParameterBuffer {
            suffix: "attn.masked_bias",
            kind: BufferKind::MaskFill,
            reason: GPT2_MASK_BUFFER_REASON,
        },
    ],
};

impl TensorKeys for GptJArch {
    fn source_layout(&self) -> SourceLayout {
        GPTJ_SOURCE_LAYOUT
    }

    /// `GPTJConfig`: `tie_word_embeddings=False`, so a silent config with
    /// no `lm_head` has lost its head rather than tied it.
    fn output_head_reuses_embedding(&self) -> bool {
        self.config().tie_word_embeddings == Some(true)
    }

    /// `nn.Linear(config.n_embd, config.vocab_size)`, biased by default.
    fn output_head_bias(&self) -> bool {
        true
    }
}

impl Norms for GptJArch {
    fn norm_type(&self) -> NormType {
        NormType::LayerNorm
    }

    /// `nn.LayerNorm` with its default affine bias, at both sites.
    fn norm_bias(&self) -> Option<bool> {
        Some(true)
    }

    /// `GPTJConfig`: `layer_norm_epsilon=1e-5`.
    fn default_norm_eps(&self) -> f32 {
        crate::defaults::DEFAULT_NORM_EPS_1E5
    }

    fn block_form(&self) -> BlockForm {
        BlockForm {
            order: SublayerOrder::Parallel,
            shared_branch_norm: true,
            ..BlockForm::default()
        }
    }
}

impl Position for GptJArch {
    fn position_policy_for_layer(&self, _layer: usize) -> PositionPolicy {
        PositionPolicy::InterleavedRope {
            theta: ROPE_BASE_DEFAULT,
            rotary_dim: self.config().rotary_dim.unwrap_or(DEFAULT_ROTARY_DIM),
        }
    }
}

impl Attention for GptJArch {
    /// `k_proj`, `v_proj`, `q_proj` and `out_proj` are `bias=False`.
    fn attention_bias(&self) -> Option<bool> {
        Some(false)
    }
}

impl FeedForward for GptJArch {
    /// `ACT2FN[activation_function]`; `GPTJConfig` defaults to `gelu_new`.
    fn activation_declaration(&self) -> ActivationDeclaration {
        match self.config().hidden_act.as_deref() {
            None => ActivationDeclaration::Nonlinearity(Activation::GeluTanh),
            declared => ActivationDeclaration::judge(declared),
        }
    }

    fn ffn_type(&self) -> FfnType {
        FfnType::Standard
    }

    /// `fc_in` and `fc_out` are biased `nn.Linear`s.
    fn ffn_bias(&self) -> Option<bool> {
        Some(true)
    }
}

impl LatentAttention for GptJArch {}
impl Embeddings for GptJArch {}
impl ModelArchitecture for GptJArch {}
