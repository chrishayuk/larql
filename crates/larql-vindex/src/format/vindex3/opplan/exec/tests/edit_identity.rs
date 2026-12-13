//! IDENTITY-002 I1: an edited model is named by what its edits hold and the
//! order they apply in. The oracle is the effective operand itself: wherever
//! two sets of edits compute different values, their identities must differ.

use std::sync::Arc;

use crate::format::vindex3::opplan::exec::backend::{PlanBackend, WeightFormat};
use crate::format::vindex3::opplan::exec::device::DevicePlanBackend;
use crate::format::vindex3::opplan::exec::identity::{ExecutionIdentity, ModelAuthority};
use crate::format::vindex3::opplan::exec::operands::{
    EditIdentity, OperandEdit, OperandOverrides, OperandSource, OperandStore,
};
use crate::format::vindex3::opplan::exec::prepared::{ExecutionSlice, PreparedOperands};
use crate::format::vindex3::opplan::exec::production::ProductionBackend;
use crate::format::vindex3::opplan::exec::reference::ReferenceBackend;
use crate::format::vindex3::opplan::{ComponentOpPlan, LayerFfn, OperandRef};

use super::device::LoopDevice;
use super::draft_slice::hybrid;

const MODEL: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const BF16_ONE: [u8; 2] = [0x80, 0x3f];

/// The up projections of two layers: two 2-D operands of one shape.
fn two_operands(plan: &ComponentOpPlan) -> [OperandRef; 2] {
    let mut dense = plan.layers.iter().filter_map(|layer| match &layer.ffn {
        Some(LayerFfn::Dense(op)) => Some(op.up.clone()),
        _ => None,
    });
    [dense.next().unwrap(), dense.next().unwrap()]
}

fn row(operand: &OperandRef, index: usize, value: f32) -> OperandEdit {
    OperandEdit::Row {
        index,
        values: vec![value; operand.shape[1]],
    }
}

fn column(operand: &OperandRef, index: usize, value: f32) -> OperandEdit {
    OperandEdit::Column {
        index,
        values: vec![value; operand.shape[0]],
    }
}

fn edits(list: &[(&OperandRef, OperandEdit)]) -> OperandOverrides {
    let mut overrides = OperandOverrides::new();
    for (operand, edit) in list {
        overrides.push(operand, edit.clone());
    }
    overrides
}

fn effective(store: &OperandStore, overrides: &OperandOverrides, at: &OperandRef) -> Vec<u32> {
    OperandSource::overlaid(store, overrides)
        .load(at)
        .unwrap()
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

/// A row and a column that cross: whichever is applied last owns the crossing
/// element. The same two edits, so a set of digests could not tell them apart.
#[test]
fn the_order_of_overlapping_edits_is_part_of_the_identity() {
    let (_h, plan, store) = hybrid();
    let [a, _] = two_operands(&plan);
    let row_last = edits(&[(&a, column(&a, 0, 2.0)), (&a, row(&a, 0, 1.0))]);
    let column_last = edits(&[(&a, row(&a, 0, 1.0)), (&a, column(&a, 0, 2.0))]);
    assert_ne!(
        effective(&store, &row_last, &a),
        effective(&store, &column_last, &a),
        "the fixture's edits overlap"
    );
    assert_ne!(row_last.identity(), column_last.identity());
}

#[test]
fn the_same_edits_in_another_set_are_the_same_identity() {
    let (_h, plan, store) = hybrid();
    let [a, b] = two_operands(&plan);
    let first = edits(&[(&a, row(&a, 0, 1.0)), (&b, row(&b, 1, 2.0))]);
    let again = edits(&[(&a, row(&a, 0, 1.0)), (&b, row(&b, 1, 2.0))]);
    assert_ne!(first.version(), again.version(), "two separate sets");
    assert_eq!(first.identity(), again.identity());
    assert_eq!(first.clone().identity(), first.identity());

    // Operands do not affect one another, so the order between them is not
    // recorded and does not need to be.
    let other_order = edits(&[(&b, row(&b, 1, 2.0)), (&a, row(&a, 0, 1.0))]);
    assert_eq!(other_order.identity(), first.identity());
    for operand in [&a, &b] {
        assert_eq!(
            effective(&store, &other_order, operand),
            effective(&store, &first, operand)
        );
    }
}

#[test]
fn every_part_of_an_edit_moves_the_identity() {
    let (_h, plan, _store) = hybrid();
    let [a, b] = two_operands(&plan);
    let replaced = |operand: &OperandRef, edit: Option<OperandEdit>| {
        let bytes: Vec<u8> = BF16_ONE.repeat(operand.shape.iter().product());
        let mut overrides = OperandOverrides::new();
        overrides.replace_bf16(operand, Arc::from(bytes)).unwrap();
        edit.into_iter().for_each(|e| overrides.push(operand, e));
        overrides
    };
    let mut other_bytes = replaced(&a, None);
    let mut bytes: Vec<u8> = BF16_ONE.repeat(a.shape.iter().product());
    bytes[0] ^= 1;
    other_bytes.replace_bf16(&a, Arc::from(bytes)).unwrap();

    let sets = [
        ("no edit", OperandOverrides::new()),
        ("a row", edits(&[(&a, row(&a, 0, 0.0))])),
        ("another row", edits(&[(&a, row(&a, 1, 0.0))])),
        ("another value", edits(&[(&a, row(&a, 0, 1.0))])),
        ("negative zero", edits(&[(&a, row(&a, 0, -0.0))])),
        ("a column", edits(&[(&a, column(&a, 0, 0.0))])),
        ("another operand", edits(&[(&b, row(&b, 0, 0.0))])),
        (
            "the row twice",
            edits(&[(&a, row(&a, 0, 0.0)), (&a, row(&a, 0, 0.0))]),
        ),
        ("replaced bytes", replaced(&a, None)),
        ("one other bit", other_bytes),
        ("replaced elsewhere", replaced(&b, None)),
        ("replaced, then a row", replaced(&a, Some(row(&a, 0, 0.0)))),
    ];
    let identities: Vec<(&str, EditIdentity)> =
        sets.iter().map(|(n, s)| (*n, s.identity())).collect();
    for (i, (name, identity)) in identities.iter().enumerate() {
        for (other, against) in &identities[i + 1..] {
            assert_ne!(identity, against, "`{name}` and `{other}`");
        }
    }
}

/// The identity is computed once and kept, so a mutation has to drop it.
#[test]
fn an_identity_already_read_is_not_kept_across_a_mutation() {
    let (_h, plan, _store) = hybrid();
    let [a, b] = two_operands(&plan);
    let mut overrides = edits(&[(&a, row(&a, 0, 1.0))]);
    let before = overrides.identity();
    overrides.push(&a, row(&a, 1, 1.0));
    let pushed = overrides.identity();
    assert_ne!(pushed, before);
    let bytes: Vec<u8> = BF16_ONE.repeat(b.shape.iter().product());
    overrides.replace_bf16(&b, Arc::from(bytes)).unwrap();
    assert_ne!(overrides.identity(), pushed);
}

/// An image keeps the identity of the edits it was compiled with. Mutating
/// the set afterwards changes the source, not what the image computes.
#[test]
fn a_prepared_image_is_named_by_the_edits_it_was_compiled_with() {
    let (_h, plan, store) = hybrid();
    let [a, _] = two_operands(&plan);
    let backend = ReferenceBackend::new();
    let digest = |overrides: &OperandOverrides| {
        let source = OperandSource::overlaid(&store, overrides);
        let ops = PreparedOperands::load(&plan, source, &backend, ExecutionSlice::Full).unwrap();
        let model = Some(ModelAuthority::new(MODEL).unwrap());
        let identity = ExecutionIdentity::of(&ops, model).unwrap();
        (ops.edits().cloned(), identity.digest())
    };
    let mut overrides = edits(&[(&a, row(&a, 0, 1.0))]);
    let (held, edited) = digest(&overrides);
    assert_eq!(held, Some(overrides.identity()));
    let (none, base) = digest(&OperandOverrides::new());
    assert_eq!(none, None, "an empty set is the base model");
    assert_ne!(edited, base);

    overrides.push(&a, row(&a, 1, 1.0));
    assert_ne!(held, Some(overrides.identity()));
    let (_, edited_again) = digest(&overrides);
    assert_ne!(edited_again, edited);
    let (_, rebuilt) = digest(&edits(&[(&a, row(&a, 0, 1.0))]));
    assert_eq!(rebuilt, edited, "the same model prepared again");
}

/// A backend that does not say its settings are covered is refused, whatever
/// else the identity states; so is one that did not prepare the image.
#[test]
fn an_image_is_reusable_only_by_the_covered_backend_that_prepared_it() {
    let (_h, plan, store) = hybrid();
    let identity = |ops: &PreparedOperands| {
        ExecutionIdentity::of(ops, Some(ModelAuthority::new(MODEL).unwrap())).unwrap()
    };
    let production = ProductionBackend::new();
    let shared: Arc<dyn PlanBackend + Send> = Arc::new(ProductionBackend::new());
    let ops = PreparedOperands::load(&plan, &store, &production, ExecutionSlice::Full).unwrap();
    identity(&ops).ensure_reusable(&production).unwrap();
    identity(&ops).ensure_reusable(&*shared).unwrap();
    identity(&ops).ensure_reusable(&shared).unwrap();

    let other = identity(&ops).ensure_reusable(&ReferenceBackend::new());
    let other = other.unwrap_err().to_string();
    assert!(other.contains("did not prepare it"), "{other}");

    let device = DevicePlanBackend::new(LoopDevice, "identity-test", WeightFormat::F32);
    let on_device = PreparedOperands::load(&plan, &store, &device, ExecutionSlice::Full).unwrap();
    let unstated = identity(&on_device).ensure_reusable(&device);
    let unstated = unstated.unwrap_err().to_string();
    assert!(unstated.contains("does not state them"), "{unstated}");
}
