//! The norm between the token lookup and layer 0, as the executors hold it.

use larql_models::config::EmbeddingNorm;

use super::super::super::EmbeddingOp;
use super::super::backend::{NormCall, PlanBackend};
use super::super::operands::OperandSource;
use crate::error::VindexError;

/// The declared norm and its operands; both empty for a weightless one.
#[derive(Debug)]
pub(in super::super) struct PreparedEmbeddingNorm {
    norm: EmbeddingNorm,
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl PreparedEmbeddingNorm {
    pub(super) fn load(
        embedding: &EmbeddingOp,
        store: OperandSource<'_>,
    ) -> Result<Option<Self>, VindexError> {
        let Some(norm) = embedding.norm else {
            return Ok(None);
        };
        let (weight, bias) = match &embedding.norm_operands {
            Some(operands) => (store.load(&operands.weight)?, store.load(&operands.bias)?),
            None => (Vec::new(), Vec::new()),
        };
        Ok(Some(Self { norm, weight, bias }))
    }

    pub(super) fn apply<B: PlanBackend + ?Sized>(&self, backend: &B, row: &[f32]) -> Vec<f32> {
        backend.norm(NormCall {
            kind: self.norm.kind,
            x: row,
            weight: &self.weight,
            bias: &self.bias,
            weight_offset: 0.0,
            eps: self.norm.eps,
        })
    }

    pub(super) fn bytes(&self) -> usize {
        std::mem::size_of_val(&self.weight[..]) + std::mem::size_of_val(&self.bias[..])
    }
}
