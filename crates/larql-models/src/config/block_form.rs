//! The block's program: which carrier each branch reads, and where a
//! two-norm block applies its norms.
//!
//! Four facts no tensor evidences. A post-residual block ships exactly
//! the tensors a pre-norm block does, a parallel block the tensors a
//! sequential one does, an absent final norm looks like a lost one, and so does the second norm of a
//! block whose branches share the first, so
//! each is DECLARED — by the checkpoint's config where a key states it, by
//! the family where none does — and the default is the ordinary sequential
//! pre-norm block with a final norm.

use serde::{Deserialize, Serialize};

/// Which carrier the FFN branch reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SublayerOrder {
    /// The FFN reads the carrier after the attention write.
    #[default]
    Sequential,
    /// Both branches read the carrier that ENTERED the layer:
    /// `h = x + attn(norm_a(x)) + ffn(norm_b(x))`.
    Parallel,
}

/// What a block's norms are applied to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NormTarget {
    /// The branch: its input (pre-norm), its output (post-norm), or both.
    /// The carrier itself is only ever added to.
    #[default]
    Branch,
    /// The carrier, after each residual add: `n = norm(x + branch(x))`,
    /// the original Transformer's (and GPT-1's) block. Each branch reads
    /// the carrier unnormalised.
    Carrier,
}

/// Whether a norm runs between the last block and the head.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinalNorm {
    /// One does; a checkpoint without its tensor has lost it.
    #[default]
    Present,
    /// None does, by declaration; a checkpoint that ships one contradicts
    /// its family.
    Absent,
}

/// One family's block program. The default is what every family that says
/// nothing has always meant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct BlockForm {
    #[serde(default)]
    pub order: SublayerOrder,
    #[serde(default)]
    pub norm_target: NormTarget,
    #[serde(default)]
    pub final_norm: FinalNorm,
    /// One norm, whose output both branches of a parallel block read
    /// (GPT-J). The layer ships no second norm to find missing, so the
    /// family says there is none. Written only when set.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub shared_branch_norm: bool,
}

impl BlockForm {
    /// Whether this is the ordinary sequential block with branch norms and
    /// a final norm.
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }
}
