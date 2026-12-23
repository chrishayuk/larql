//! How a family's GGUF export is translated back to its HF shape.
//!
//! llama.cpp names architectures and tensors its own way, and some families
//! carry facts in GGUF metadata that the flat HF mapping cannot express. Each
//! registry row owns those differences for its family, so the GGUF loader
//! holds no family names of its own.

use crate::loading::gguf::GgufFile;

use super::{find_architecture, ArchitectureEntry, ARCHITECTURE_REGISTRY};

/// Writes family-specific HF config keys derived from a GGUF file.
pub type GgufConfigHook = fn(&GgufFile, &mut serde_json::Value);

/// One family's GGUF translation rules.
#[derive(Clone, Copy, Debug)]
pub struct GgufTranslation {
    /// `(gguf_architecture, hf_model_type)` spellings that differ. A GGUF
    /// architecture not listed anywhere is taken as its own `model_type`.
    pub aliases: &'static [(&'static str, &'static str)],
    /// Tensor-name replacements applied before the shared GGUF→HF table, for
    /// families whose layer layout the shared table gets wrong.
    pub key_replacements: &'static [(&'static str, &'static str)],
    /// Family-specific config keys the flat metadata mapping cannot express.
    pub config: Option<GgufConfigHook>,
}

impl GgufTranslation {
    /// A family whose GGUF export needs no translation beyond the shared one.
    pub const NONE: Self = Self {
        aliases: &[],
        key_replacements: &[],
        config: None,
    };

    /// A family that normalises each sublayer's output and nothing before it
    /// (OLMo-2, EXAONE-4). Not in the shared table: there `ffn_norm` already
    /// owns the `post_attention_layernorm` name, for the llama layout.
    pub const POST_NORM: Self = Self {
        key_replacements: &[
            ("post_attention_norm.", "post_attention_layernorm."),
            ("post_ffw_norm.", "post_feedforward_layernorm."),
        ],
        ..Self::NONE
    };
}

/// Row order of the Q and K projections in a GGUF export.
///
/// HF pairs a head's rotary dimensions split-half: row `i` rotates with row
/// `i + head_dim / 2`. ggml's "normal" RoPE pairs consecutive rows, and the
/// converter reorders the projections to suit it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GgufQkRowLayout {
    /// Rows are as the HF checkpoint stores them.
    HfOrder,
    /// Rotary pairs are interleaved into consecutive rows, per head, with K
    /// using the key/value head count.
    Interleaved,
    /// As [`Self::Interleaved`], but established only when the query and
    /// key/value head counts are equal: these converters divide the two
    /// counts, which is a different reordering from the one ggml's RoPE needs.
    InterleavedForEqualHeads,
}

/// GGUF architectures whose converter interleaves Q/K rows. Established from
/// llama.cpp d48a56e: `undo_permute` or an explicit `LlamaModel.permute` in
/// `conversion/*.py`, and `LLAMA_ROPE_TYPE_NORM` in `llama_model_rope_type`.
/// Both are needed. `llama4` and `command-r` use the normal RoPE without
/// being reordered, because their HF rotary is interleaved to begin with.
const INTERLEAVED_QK_ARCHITECTURES: &[&str] = &[
    "llama",
    "llama-embed",
    "arcee",
    "arctic",
    "bailingmoe",
    "chameleon",
    "deci",
    "deepseek",
    "granite",
    "granitehybrid",
    "granitemoe",
    "internlm2",
    "llada",
    "minicpm",
    "mistral3",
    "olmo",
    "smollm3",
];
const INTERLEAVED_QK_ARCHITECTURES_EQUAL_HEADS: &[&str] = &["baichuan", "xverse"];

/// How a GGUF `general.architecture` orders its Q/K projection rows.
pub fn gguf_qk_row_layout(gguf_architecture: &str) -> GgufQkRowLayout {
    if INTERLEAVED_QK_ARCHITECTURES.contains(&gguf_architecture) {
        GgufQkRowLayout::Interleaved
    } else if INTERLEAVED_QK_ARCHITECTURES_EQUAL_HEADS.contains(&gguf_architecture) {
        GgufQkRowLayout::InterleavedForEqualHeads
    } else {
        GgufQkRowLayout::HfOrder
    }
}

/// The HF `model_type` a GGUF `general.architecture` denotes.
pub fn gguf_model_type(gguf_architecture: &str) -> &str {
    ARCHITECTURE_REGISTRY
        .iter()
        .flat_map(|entry| entry.gguf.aliases)
        .find(|(gguf, _)| *gguf == gguf_architecture)
        .map_or(gguf_architecture, |(_, hf)| hf)
}

/// The registry row a GGUF `general.architecture` resolves to, if any.
pub fn find_gguf_architecture(gguf_architecture: &str) -> Option<&'static ArchitectureEntry> {
    find_architecture(gguf_model_type(gguf_architecture))
}
