//! Attention over another layer's keys and values.
//!
//! The layer computes a query and an output projection. The rows it attends
//! over belong to [`SharedKvOp::source`], and already include the current
//! position's: the source ran earlier in the same step.
//!
//! Its own variant of [`LayerAttention`](super::LayerAttention), so a
//! consumer that knows only the ordinary form cannot read the K/V weights a
//! checkpoint may ship for this layer and never use.

use super::super::graph::policy::AttentionSpan;
use super::OperandRef;
use larql_models::config::{PositionPolicy, QkNormScope};
use serde::Serialize;

/// The query half of QK normalisation.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct QueryNormOp {
    pub scope: QkNormScope,
    pub weight_offset: f32,
    pub weight: OperandRef,
}

/// One layer that reads another layer's K/V state.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SharedKvOp {
    /// The layer that computes and owns the rows.
    pub source: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub query_scale: Option<f64>,
    pub score_scale: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logit_softcapping: Option<f32>,
    pub span: AttentionSpan,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub window: Option<usize>,
    pub position: PositionPolicy,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub q_norm: Option<QueryNormOp>,
    pub q: OperandRef,
    pub o: OperandRef,
    /// The K/V tensors kept for this layer and never read. Names, not
    /// operands: nothing can bind them.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub retained: Vec<String>,
}
