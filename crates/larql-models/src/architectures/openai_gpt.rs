//! GPT-1 architecture (`OpenAIGPTLMHeadModel`, `openai-gpt`, 2018).
//!
//! GPT-2's tensors under a different block. Each difference is read from
//! `transformers.models.openai.modeling_openai`:
//!
//! - **The norms act on the carrier, after each residual add**:
//!   `n = ln_1(x + attn(x)); h = ln_2(n + mlp(n))`. The checkpoint ships
//!   `ln_1` and `ln_2` at GPT-2's shapes, so the block is declared here;
//!   nothing about the tensors says it.
//! - **No final norm.** The last block's `ln_2` is what the head reads.
//! - **`afn` names its own table**: `"gelu"` there is `gelu_new`, the tanh
//!   approximation, where the same word in `hidden_act` is the exact GELU.
//!
//! Shared with GPT-2: `Conv1D` storage with Q, K, V fused in `c_attn`, a
//! bias on every projection and norm, a non-gated MLP of width
//! `4 * n_embd`, learned absolute positions (`positions_embed`,
//! `n_positions` rows) and a head tied to the token embedding.

use crate::architectures::gpt2::GPT2_MASK_BUFFER_REASON;
use crate::config::{
    Activation, ActivationDeclaration, BlockForm, BufferKind, FfnType, FinalNorm, FusedOrder,
    FusedProjection, ModelArchitecture, ModelConfig, NonParameterBuffer, NormTarget, NormType,
    SourceLayout,
};

pub struct OpenAiGptArch {
    config: ModelConfig,
}

impl OpenAiGptArch {
    pub fn from_config(config: ModelConfig) -> Self {
        Self { config }
    }
}

use crate::config::architecture_prelude::*;

impl ArchitectureCore for OpenAiGptArch {
    fn family(&self) -> &str {
        "openai-gpt"
    }

    fn config(&self) -> &ModelConfig {
        &self.config
    }
}

const OPENAI_GPT_SOURCE_LAYOUT: SourceLayout = SourceLayout {
    input_major: &["attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj"],
    fused: &[FusedProjection {
        module: "attn.c_attn",
        parts: &["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
        order: FusedOrder::Blocks,
    }],
    buffers: &[NonParameterBuffer {
        suffix: "attn.bias",
        kind: BufferKind::CausalMask,
        reason: GPT2_MASK_BUFFER_REASON,
    }],
};

impl TensorKeys for OpenAiGptArch {
    fn position_embed_key(&self) -> Option<&str> {
        Some("positions_embed.weight")
    }

    fn source_layout(&self) -> SourceLayout {
        OPENAI_GPT_SOURCE_LAYOUT
    }
}

impl Norms for OpenAiGptArch {
    fn norm_type(&self) -> NormType {
        NormType::LayerNorm
    }

    /// `nn.LayerNorm` with its default affine bias, at both sites.
    fn norm_bias(&self) -> Option<bool> {
        Some(true)
    }

    /// `OpenAIGPTConfig`: `layer_norm_epsilon=1e-5`.
    fn default_norm_eps(&self) -> f32 {
        crate::defaults::DEFAULT_NORM_EPS_1E5
    }

    fn block_form(&self) -> BlockForm {
        BlockForm {
            norm_target: NormTarget::Carrier,
            final_norm: FinalNorm::Absent,
            ..BlockForm::default()
        }
    }
}

impl FeedForward for OpenAiGptArch {
    /// `ACT_FNS[config.afn]`, whose words are not `hidden_act`'s.
    fn activation_declaration(&self) -> ActivationDeclaration {
        match self.config().hidden_act.as_deref() {
            // `OpenAIGPTConfig`: `afn="gelu"`.
            None => ActivationDeclaration::Nonlinearity(Activation::GeluTanh),
            Some(word) => Activation::from_afn_name(word).map_or_else(
                || ActivationDeclaration::judge(Some(word)),
                ActivationDeclaration::Nonlinearity,
            ),
        }
    }

    fn ffn_type(&self) -> FfnType {
        FfnType::Standard
    }

    /// `Conv1D` always carries a bias.
    fn ffn_bias(&self) -> Option<bool> {
        Some(true)
    }
}

impl Position for OpenAiGptArch {}
impl Attention for OpenAiGptArch {
    /// `Conv1D` always carries a bias.
    fn attention_bias(&self) -> Option<bool> {
        Some(true)
    }
}
impl LatentAttention for OpenAiGptArch {}
impl Embeddings for OpenAiGptArch {}
impl ModelArchitecture for OpenAiGptArch {}
