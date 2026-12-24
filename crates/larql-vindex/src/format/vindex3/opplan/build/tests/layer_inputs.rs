//! The stream's closure: every operand it names, and none it does not.

use super::*;
use crate::format::vindex3::encode::segment::SegmentTensor;
use crate::format::vindex3::fixtures::encode_fixture_container;
use crate::format::vindex3::fixtures_gemma4_shared::{miniature_gemma4_shared, SharedForm};
use crate::format::vindex3::graph::{Component, LayerOperator, LogicalObject};
use crate::format::vindex3::inspect::inspect_container;
use std::collections::BTreeMap;

const WIDTH: usize = 4;
const KINDS: [ObjectKind; 3] = [
    ObjectKind::LayerInputTable,
    ObjectKind::LayerInputProjection,
    ObjectKind::LayerInputNorm,
];

/// The miniature's component, and its stream objects with their tensors.
struct Closed {
    component: Component,
    owned: Vec<(LogicalObject, Vec<SegmentTensor>)>,
}

fn closed() -> Closed {
    let checkpoint = tempfile::tempdir().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let write = |at: &std::path::Path| {
        let form = SharedForm {
            stream: WIDTH,
            ..Default::default()
        };
        miniature_gemma4_shared(at, form);
    };
    encode_fixture_container(write, checkpoint.path(), dir.path(), "gemma4");
    let inspection = inspect_container(dir.path(), false).unwrap();
    let owned = inspection
        .graph
        .objects
        .iter()
        .filter(|o| KINDS.contains(&o.kind))
        .map(|o| {
            let tensors = object_tensors(&inspection, dir.path(), o).unwrap();
            (o.clone(), tensors)
        })
        .collect();
    Closed {
        component: inspection.graph.primary_text_component().unwrap().clone(),
        owned,
    }
}

impl Closed {
    fn defects(&self, placement: NormPlacement) -> (bool, Vec<String>) {
        let tables: BTreeMap<_, _> = self
            .owned
            .iter()
            .map(|(object, tensors)| (object.kind, (object, tensors.clone())))
            .collect();
        let surface = self.component.execution.as_ref().unwrap();
        let mut defects = Vec::new();
        let found = stream_operands(surface, &self.component, placement, &tables, &mut defects);
        let named = defects.iter().map(|d| format!("{d:?}")).collect();
        (found.is_some(), named)
    }

    fn only_defect(&self) -> String {
        let (_, defects) = self.defects(NormPlacement::PrePost);
        assert_eq!(defects.len(), 1, "{defects:?}");
        defects[0].clone()
    }
}

#[test]
fn a_declared_stream_closes_over_its_three_objects() {
    assert_eq!(closed().defects(NormPlacement::PrePost), (true, vec![]));
}

#[test]
fn a_missing_a_doubled_and_a_misshapen_object_are_each_named() {
    for (index, kind) in KINDS.iter().enumerate() {
        let position = |c: &Closed| c.owned.iter().position(|(o, _)| o.kind == *kind).unwrap();
        let mut missing = closed();
        missing.owned.remove(position(&missing));
        let defect = missing.only_defect();
        assert!(defect.contains(kind.name()), "{index}: {defect}");
        assert!(defect.contains("owns no such object"), "{defect}");

        let mut doubled = closed();
        let at = position(&doubled);
        let again = doubled.owned[at].1[0].clone();
        doubled.owned[at].1.push(again);
        assert!(doubled.only_defect().contains("found 2"));

        let mut misshapen = closed();
        let at = position(&misshapen);
        misshapen.owned[at].1[0].shape[0] += 1;
        assert!(misshapen.only_defect().contains("GeometryMismatch"));
    }
}

#[test]
fn a_component_without_a_stream_owns_none_of_its_objects() {
    let mut undeclared = closed();
    undeclared.component.layer_input_stream = None;
    let (found, defects) = undeclared.defects(NormPlacement::PrePost);
    assert!(!found);
    assert_eq!(defects.len(), KINDS.len());
    assert!(defects.iter().all(|d| d.contains("read by nothing")));
    undeclared.owned.clear();
    assert_eq!(
        undeclared.defects(NormPlacement::PrePost),
        (false, Vec::new())
    );
}

/// Each form changes what the stream reads or where it lands, and no model
/// that combines them has been read.
#[test]
fn forms_no_model_combines_with_a_stream_are_unjudged() {
    let (_, defects) = closed().defects(NormPlacement::PostResidual);
    assert!(defects[0].contains("norms that replace the residual"));

    let mut projected = closed();
    let surface = projected.component.execution.as_mut().unwrap();
    surface.head.as_mut().unwrap().projected_width = Some(WIDTH);
    assert!(projected.only_defect().contains("a token width of its own"));

    let mut recurrent = closed();
    recurrent.component.attention.as_mut().unwrap()[0].operator = LayerOperator::Mla;
    assert!(recurrent.only_defect().contains("attend by softmax"));
}

#[test]
fn a_layers_operands_follow_the_declaration() {
    let without = base_ops();
    let with = LayerOps {
        layer_input: true,
        ..base_ops()
    };
    let stream = closed().component.layer_input_stream;
    let hidden = 32;
    for (role, shape) in
        LAYER_INPUT_ROLES
            .into_iter()
            .zip([vec![WIDTH, hidden], vec![hidden, WIDTH], vec![hidden]])
    {
        assert!(!required_roles(&without).contains(&role));
        assert_eq!(absent_op(role, &without), Some(LAYER_INPUT_WITHOUT_STREAM));
        assert!(required_roles(&with).contains(&role));
        assert_eq!(absent_op(role, &with), None);
        assert_eq!(layer_input_shape(role, stream, hidden), Some(shape));
        assert_eq!(layer_input_shape(role, None, hidden), None);
    }
    assert_eq!(layer_input_shape(OperandRole::AttnQ, stream, hidden), None);
}
