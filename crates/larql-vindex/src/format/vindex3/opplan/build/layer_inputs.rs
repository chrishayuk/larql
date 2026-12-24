//! Closure of the per-layer input stream: its three objects, each layer's
//! three operands, and the block forms it is judged beside.

use std::collections::BTreeMap;

use super::super::super::encode::segment::SegmentTensor;
use super::super::super::graph::surface::ExecutionSurface;
use super::super::super::graph::{
    Component, LayerOperator, LogicalObject, NormPlacement, ObjectKind, OperandRole,
};
use super::super::{ClosureDefect, LayerInputOp, LayerInputStreamOp, NormOp};
use super::head_objects::hold_shape;
use super::operand_ref::{norm_op, operand};
use larql_models::config::{LayerInputStream, NormSpec};

/// The roles every layer supplies under a declared stream, and none otherwise.
pub(super) const LAYER_INPUT_ROLES: [OperandRole; 3] = [
    OperandRole::LayerInputGate,
    OperandRole::LayerInputProjection,
    OperandRole::PostLayerInputNorm,
];

/// What a layer's stream operand requires when no stream is declared.
pub(super) const LAYER_INPUT_WITHOUT_STREAM: &str =
    "a per-layer input stream (the component declares none)";

type Tables<'a> = BTreeMap<ObjectKind, (&'a LogicalObject, Vec<SegmentTensor>)>;

/// The stream's own operands, by object id.
pub(super) struct StreamOperands {
    stream: LayerInputStream,
    table: (String, SegmentTensor),
    projection: (String, SegmentTensor),
    norm: (String, SegmentTensor),
}

impl StreamOperands {
    pub(super) fn op(self, spec: NormSpec) -> LayerInputStreamOp {
        LayerInputStreamOp {
            stream: self.stream,
            table: operand(&self.table.0, &self.table.1),
            projection: operand(&self.projection.0, &self.projection.1),
            norm: NormOp {
                eps: self.stream.norm_eps,
                ..norm_op(spec, &self.norm.0, &self.norm.1)
            },
        }
    }
}

/// One layer's op, once closure has found its three operands.
pub(super) fn layer_input_op(
    stream: LayerInputStream,
    spec: NormSpec,
    stack: &str,
    slot: &BTreeMap<OperandRole, SegmentTensor>,
) -> LayerInputOp {
    LayerInputOp {
        gate: operand(stack, &slot[&OperandRole::LayerInputGate]),
        projection: operand(stack, &slot[&OperandRole::LayerInputProjection]),
        norm: norm_op(spec, stack, &slot[&OperandRole::PostLayerInputNorm]),
        activation: stream.activation,
    }
}

/// The shape of a layer's stream operand; `None` for every other role.
pub(super) fn layer_input_shape(
    role: OperandRole,
    stream: Option<LayerInputStream>,
    hidden: usize,
) -> Option<Vec<usize>> {
    let width = stream?.width;
    match role {
        OperandRole::LayerInputGate => Some(vec![width, hidden]),
        OperandRole::LayerInputProjection => Some(vec![hidden, width]),
        OperandRole::PostLayerInputNorm => Some(vec![hidden]),
        _ => None,
    }
}

/// The stream's three objects: all present, one tensor each, iff the
/// component declares it.
pub(super) fn stream_operands(
    surface: &ExecutionSurface,
    component: &Component,
    placement: NormPlacement,
    tables: &Tables<'_>,
    defects: &mut Vec<ClosureDefect>,
) -> Option<StreamOperands> {
    let stream = component.layer_input_stream;
    if let Some(form) = stream.and_then(|_| unjudged_form(surface, component, placement)) {
        defects.push(ClosureDefect::UnjudgedSemantic {
            component: component.id.clone(),
            fact: format!("where a per-layer input lands beside {form}"),
            required_by: "the per-layer input stream".to_string(),
        });
    }
    let all = component.num_layers * stream.map_or(0, |s| s.width);
    let vocab = surface.head.as_ref().map_or(0, |h| h.vocab_size);
    let mut one = |kind: ObjectKind, shape: &[usize]| {
        let detail = match (stream, tables.get(&kind)) {
            (None, None) => return None,
            (Some(_), Some((object, tensors))) => {
                if let [tensor] = tensors.as_slice() {
                    hold_shape(object, tensor, shape, defects);
                    return Some((object.id.clone(), tensor.clone()));
                }
                format!("expected exactly 1 tensor, found {}", tensors.len())
            }
            (Some(_), None) => "the component declares a per-layer input stream and owns no such \
                                object"
                .to_string(),
            (None, Some(_)) => {
                "present on a component that declares no per-layer input stream — it would be \
                 read by nothing"
                    .to_string()
            }
        };
        defects.push(ClosureDefect::ObjectShape {
            object: format!("{}.{}", component.id, kind.name()),
            detail,
        });
        None
    };
    let table = one(ObjectKind::LayerInputTable, &[vocab, all]);
    let projection = one(
        ObjectKind::LayerInputProjection,
        &[all, component.hidden_size],
    );
    let norm = one(ObjectKind::LayerInputNorm, &[stream.map_or(0, |s| s.width)]);
    Some(StreamOperands {
        stream: stream?,
        table: table?,
        projection: projection?,
        norm: norm?,
    })
}

/// A declared form no published model combines with the stream.
fn unjudged_form(
    surface: &ExecutionSurface,
    component: &Component,
    placement: NormPlacement,
) -> Option<&'static str> {
    let head = surface.head.as_ref();
    let softmax = |l: &super::super::super::graph::AttentionLayerPolicy| {
        matches!(l.operator, LayerOperator::Softmax)
    };
    let forms = [
        (
            !surface.residual_topology.is_single_stream(),
            "a residual that is not one stream",
        ),
        (
            placement == NormPlacement::PostResidual,
            "norms that replace the residual",
        ),
        (
            head.is_some_and(|h| h.input_position.is_some()),
            "a learned input position table",
        ),
        (
            head.is_some_and(|h| h.projected_width.is_some()),
            "a token width of its own",
        ),
        (
            !component.attention.iter().flatten().all(softmax),
            "a layer that does not attend by softmax",
        ),
    ];
    forms
        .into_iter()
        .find_map(|(declared, name)| declared.then_some(name))
}
