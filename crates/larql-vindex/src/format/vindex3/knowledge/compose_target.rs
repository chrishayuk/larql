//! Which FFN layers a compose edit can be installed on (#907).
//!
//! A compose install writes one feature slot as three vectors: a gate row,
//! an up row and a down column. That is the whole feature only when the
//! layer's FFN is gated and carries no biases:
//!
//! - **A declared up or down bias** is part of every feature. The overlay
//!   rewrites the slot's rows and column but not `up_bias[feature]`, so an
//!   installed feature would fire with the replaced slot's old bias — the
//!   executed edit is not the one that was computed (GPT-2, GPT-Neo).
//! - **An ungated FFN** has one detector matrix, `up`. The install writes a
//!   gate row and an up row, both onto `up` at the same index, and the later
//!   edit overwrites the earlier: execution runs the up row while browse
//!   scores the gate row.
//!
//! Until bias-aware, ungated-aware editing exists, every path that would
//! install vectors on such a layer refuses it: `INSERT`, `APPLY PATCH`, and
//! the derivation of execution edits from the overlay.

use crate::error::VindexError;
use crate::format::vindex3::opplan::{ComponentOpPlan, LayerFfn, OperandRef};
use crate::patch::format::{PatchOp, VindexPatch};

/// The issue that tracks bias-aware and ungated-aware compose editing.
pub const COMPOSE_LAYOUT_ISSUE: &str = "#907";

/// The three operands a compose slot edit writes: the gate and up rows and
/// the down column of one gated, bias-free dense FFN.
#[derive(Debug, Clone, Copy)]
pub struct ComposeFfn<'a> {
    pub gate: &'a OperandRef,
    pub up: &'a OperandRef,
    pub down: &'a OperandRef,
}

/// The operands of `layer`'s dense FFN, when a compose edit can address
/// them exactly. Refuses a layer beyond the plan, a routed layer, an FFN
/// that declares an up or down bias, and an ungated FFN.
pub fn compose_ffn(plan: &ComponentOpPlan, layer: usize) -> Result<ComposeFfn<'_>, VindexError> {
    let layer_plan = plan.layers.get(layer).ok_or_else(|| {
        VindexError::Parse(format!("overlay addresses layer {layer} beyond the plan"))
    })?;
    let Some(LayerFfn::Dense(ffn)) = &layer_plan.ffn else {
        return Err(VindexError::Parse(format!(
            "layer {layer} is routed — compose installs on MoE layers are a later role rung"
        )));
    };
    let biases: Vec<&str> = [("up_bias", &ffn.up_bias), ("down_bias", &ffn.down_bias)]
        .into_iter()
        .filter_map(|(name, bias)| bias.as_ref().map(|_| name))
        .collect();
    if !biases.is_empty() {
        return Err(VindexError::Parse(format!(
            "INSERT cannot yet edit an FFN with biases: layer {layer} declares {}, which a feature slot \
             edit does not rewrite, so an installed feature would fire with the replaced slot's bias; \
             see {COMPOSE_LAYOUT_ISSUE}",
            biases.join(" and ")
        )));
    }
    let Some(gate) = ffn.gate.as_ref() else {
        return Err(VindexError::Parse(format!(
            "INSERT cannot yet edit an ungated FFN: layer {layer} has one detector matrix (`up`), and a \
             feature slot edit writes a gate row and an up row to it, so one overwrites the other; see \
             {COMPOSE_LAYOUT_ISSUE}"
        )));
    };
    Ok(ComposeFfn {
        gate,
        up: &ffn.up,
        down: &ffn.down,
    })
}

/// Refuse a patch that installs feature vectors on a layer [`compose_ffn`]
/// refuses. Checked whole, before anything is applied; an op that carries no
/// vector (a delete, a meta-only update) changes no FFN weight and passes.
pub fn check_patch_compose_targets(
    patch: &VindexPatch,
    plan: &ComponentOpPlan,
) -> Result<(), VindexError> {
    for (i, op) in patch.operations.iter().enumerate() {
        let (layer, carries_vectors) = match op {
            PatchOp::Insert {
                layer,
                gate_vector_b64,
                up_vector_b64,
                down_vector_b64,
                ..
            }
            | PatchOp::Update {
                layer,
                gate_vector_b64,
                up_vector_b64,
                down_vector_b64,
                ..
            } => (
                *layer,
                gate_vector_b64.is_some() || up_vector_b64.is_some() || down_vector_b64.is_some(),
            ),
            _ => continue,
        };
        if carries_vectors {
            compose_ffn(plan, layer)
                .map_err(|e| VindexError::Parse(format!("patch op {i}: {e}")))?;
        }
    }
    Ok(())
}
