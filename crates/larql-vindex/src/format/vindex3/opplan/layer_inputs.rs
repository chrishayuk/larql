//! The per-token input stream and each layer's read of it.

use larql_models::config::{Activation, LayerInputStream};
use serde::Serialize;

use super::{NormOp, OperandRef};

/// Builds every layer's slice for one token, ahead of layer 0. The arithmetic
/// is [`LayerInputStream`]'s.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LayerInputStreamOp {
    pub stream: LayerInputStream,
    /// `[vocab, layers · width]`: a lookup, one row per position.
    pub table: OperandRef,
    /// `[layers · width, hidden]`, over the embedding as it enters layer 0.
    pub projection: OperandRef,
    /// Over each projected slice, `[width]`.
    pub norm: NormOp,
}

/// One layer's read of its slice, after the FFN's residual add and before the
/// layer scale: `h += norm(projection · (activation(gate · h) ⊙ slice))`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LayerInputOp {
    /// `[width, hidden]`.
    pub gate: OperandRef,
    /// `[hidden, width]`.
    pub projection: OperandRef,
    pub norm: NormOp,
    pub activation: Activation,
}
