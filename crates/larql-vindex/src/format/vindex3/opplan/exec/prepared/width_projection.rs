//! A learned projection between the token width and the stack's, as the
//! executors hold it: widened to f32, like the other operands outside the
//! layers.

use super::super::super::OperandRef;
use super::super::backend::{PlanBackend, ProjectCall, WeightSlice};
use super::super::operands::OperandSource;
use crate::error::VindexError;

/// `[out_dim, in_dim]`, row-major.
#[derive(Debug)]
pub(in super::super) struct WidthProjection {
    weight: Vec<f32>,
    out_dim: usize,
    in_dim: usize,
}

impl WidthProjection {
    pub(super) fn load(
        operand: Option<&OperandRef>,
        store: OperandSource<'_>,
    ) -> Result<Option<Self>, VindexError> {
        operand.map(|operand| Self::of(operand, store)).transpose()
    }

    pub(super) fn of(operand: &OperandRef, store: OperandSource<'_>) -> Result<Self, VindexError> {
        let &[out_dim, in_dim] = operand.shape.as_slice() else {
            return Err(VindexError::Parse(format!(
                "`{}` projects between widths and must be a matrix, not {:?}",
                operand.tensor, operand.shape
            )));
        };
        Ok(Self {
            weight: store.load(operand)?,
            out_dim,
            in_dim,
        })
    }

    pub(super) fn in_dim(&self) -> usize {
        self.in_dim
    }

    pub(super) fn out_dim(&self) -> usize {
        self.out_dim
    }

    pub(super) fn apply<B: PlanBackend + ?Sized>(
        &self,
        backend: &B,
        x: &[f32],
    ) -> Result<Vec<f32>, VindexError> {
        backend.project(ProjectCall {
            weight: WeightSlice::F32(&self.weight),
            out_dim: self.out_dim,
            in_dim: self.in_dim,
            x,
        })
    }

    pub(super) fn bytes(&self) -> usize {
        std::mem::size_of_val(&self.weight[..])
    }
}
