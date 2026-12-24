//! Plan references to closed operands.

use super::super::super::encode::segment::SegmentTensor;
use super::super::{NormOp, OperandRef};
use larql_models::config::NormSpec;

pub(super) fn operand(object: &str, tensor: &SegmentTensor) -> OperandRef {
    OperandRef {
        object: object.to_string(),
        tensor: tensor.name.clone(),
        dtype: tensor.dtype.clone(),
        shape: tensor.shape.clone(),
    }
}

/// The spec travels whole: kind, epsilon and weight offset all come from the
/// site being built, never from a model-scope answer.
pub(super) fn norm_op(spec: NormSpec, object: &str, tensor: &SegmentTensor) -> NormOp {
    NormOp {
        kind: spec.kind,
        eps: spec.eps,
        weight_offset: spec.weight_offset,
        weight: operand(object, tensor),
        bias: None,
    }
}
