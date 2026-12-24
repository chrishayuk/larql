//! OPT architecture (`OPTForCausalLM`, Meta, 2022).
//!
//! GPT-2's pre-norm block with separate `nn.Linear` projections. Each
//! difference is read from `transformers.models.opt.modeling_opt`:
//!
//! - **The learned position table starts two rows late.**
//!   `OPTLearnedPositionalEmbedding` allocates `max_position_embeddings + 2`
//!   rows and reads row `position + 2`; the first two serve padding only.
//! - **`do_layer_norm_before`** (default `true`) chooses the block. `false`
//!   (the 350M checkpoint alone) norms the carrier after each residual add,
//!   as GPT-1 does, and builds no final norm.
//! - **ReLU**, by default and in every released checkpoint.
//! - **`word_embed_proj_dim`**: a token embedding whose width is not the
//!   stack's (the 350M checkpoint alone) is projected up by `project_in`
//!   before the position row is added, and the stack's output is projected
//!   down by `project_out` before the tied head. Neither has a bias.
//! - **`enable_bias`** (default `true`) biases Q, K, V, the output
//!   projection and both FFN projections together.
//!
//! The FFN width is spelled `ffn_dim`; the head is tied by default.

use crate::config::{
    Activation, ActivationDeclaration, BlockForm, FfnType, FinalNorm, ModelArchitecture,
    ModelConfig, NormTarget, NormType,
};

pub struct OptArch {
    config: ModelConfig,
}

impl OptArch {
    pub fn from_config(config: ModelConfig) -> Self {
        Self { config }
    }
}

use crate::config::architecture_prelude::*;

/// `OPTLearnedPositionalEmbedding.offset`. No config key states it.
const OPT_POSITION_ROW_OFFSET: usize = 2;

/// `OPTConfig`: `enable_bias=True`.
const OPT_ENABLE_BIAS_DEFAULT: bool = true;

/// `OPTConfig`: `do_layer_norm_before=True`.
const OPT_LAYER_NORM_BEFORE_DEFAULT: bool = true;

impl ArchitectureCore for OptArch {
    fn family(&self) -> &str {
        "opt"
    }

    fn config(&self) -> &ModelConfig {
        &self.config
    }
}

impl TensorKeys for OptArch {
    fn position_embed_key(&self) -> Option<&str> {
        Some("decoder.embed_positions.weight")
    }
}

impl Norms for OptArch {
    fn norm_type(&self) -> NormType {
        NormType::LayerNorm
    }

    /// `nn.LayerNorm` with its default affine bias, at every site.
    fn norm_bias(&self) -> Option<bool> {
        Some(true)
    }

    /// `nn.LayerNorm`'s own default: OPT passes none and declares none.
    fn default_norm_eps(&self) -> f32 {
        crate::defaults::DEFAULT_NORM_EPS_1E5
    }

    fn block_form(&self) -> BlockForm {
        let cfg = self.config();
        if !cfg
            .do_layer_norm_before
            .unwrap_or(OPT_LAYER_NORM_BEFORE_DEFAULT)
        {
            return BlockForm {
                norm_target: NormTarget::Carrier,
                final_norm: FinalNorm::Absent,
                ..BlockForm::default()
            };
        }
        BlockForm {
            final_norm: match cfg.remove_final_layer_norm {
                Some(true) => FinalNorm::Absent,
                Some(false) | None => FinalNorm::Present,
            },
            ..BlockForm::default()
        }
    }
}

impl Position for OptArch {
    fn input_position_row_offset(&self) -> usize {
        OPT_POSITION_ROW_OFFSET
    }
}

impl Attention for OptArch {
    fn attention_bias(&self) -> Option<bool> {
        self.config()
            .attention_bias
            .or(Some(OPT_ENABLE_BIAS_DEFAULT))
    }
}

impl FeedForward for OptArch {
    /// `ACT2FN[activation_function]`; `OPTConfig` defaults to `relu`.
    fn activation_declaration(&self) -> ActivationDeclaration {
        match self.config().hidden_act.as_deref() {
            None => ActivationDeclaration::Nonlinearity(Activation::Relu),
            declared => ActivationDeclaration::judge(declared),
        }
    }

    fn ffn_type(&self) -> FfnType {
        FfnType::Standard
    }

    fn ffn_bias(&self) -> Option<bool> {
        self.config().mlp_bias.or(Some(OPT_ENABLE_BIAS_DEFAULT))
    }
}

impl LatentAttention for OptArch {}
impl Embeddings for OptArch {
    /// `OPTDecoder` builds `project_in` and `project_out` exactly when
    /// `word_embed_proj_dim != hidden_size`.
    fn projected_embedding_width(&self) -> Option<usize> {
        self.config()
            .word_embed_proj_dim
            .filter(|width| *width != self.config().hidden_size)
    }
}
impl ModelArchitecture for OptArch {}
