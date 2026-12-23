//! A layer whose experts are placed elsewhere holds no bank of its own, so
//! a program it cannot complete has to refuse before anything is computed:
//! there is no local arithmetic to fall back to.
use std::sync::Arc;

use super::super::norm_values;
use super::fixture::*;
use crate::error::VindexError;
use crate::format::vindex3::opplan::exec::backend::WeightFormat;
use crate::format::vindex3::opplan::exec::experts::FfnOperands;
use crate::format::vindex3::opplan::exec::production::ProductionBackend;
use crate::format::vindex3::opplan::exec::routed_experts::{ExpertOutput, RoutedExpertProvider};
use crate::format::vindex3::opplan::RoutedFfnOp;

const LAYER: usize = 0;

/// Fails the test if a refused layer still asks for an expert.
struct Unreached;

impl RoutedExpertProvider for Unreached {
    fn apply(&self, _: usize, _: &[f32], _: &[usize]) -> Result<Vec<ExpertOutput>, VindexError> {
        unreachable!("a refused layer must not reach its provider")
    }
}

fn coordinator(fixture: &RoutedFixture) -> FfnOperands {
    FfnOperands::load_routed_coordinator(&routed(&fixture.op), (&fixture.store).into(), LAYER)
        .unwrap()
}

/// Two positions through the block entry point.
fn block_refusal(operands: &FfnOperands, op: &RoutedFfnOp) -> String {
    let (a, b) = (
        norm_values(HIDDEN, INPUT_SEED),
        norm_values(HIDDEN, INPUT_SEED + 1),
    );
    let rows = [a.as_slice(), b.as_slice()];
    operands
        .apply_from_residual_many(&routed(op), &ProductionBackend::new(), &rows, &rows, HIDDEN)
        .unwrap_err()
        .to_string()
}

#[test]
fn a_placed_layer_without_a_provider_refuses_one_position_and_a_block() {
    let fixture = routed_fixture();
    let operands = coordinator(&fixture);
    let one = operands
        .apply(
            &routed(&fixture.op),
            &ProductionBackend::new(),
            &norm_values(HIDDEN, INPUT_SEED),
            HIDDEN,
        )
        .unwrap_err()
        .to_string();
    for err in [one, block_refusal(&operands, &fixture.op)] {
        assert!(err.contains("provider is not bound"), "{err}");
    }
}

/// The bank is the workers' to account for: the coordinator holds none of
/// it, so it reports none of it.
#[test]
fn a_placed_layer_binds_no_expert_bank() {
    let fixture = routed_fixture();
    let ffn = routed(&fixture.op);
    let resident = load(&fixture.op, &fixture.store, WeightFormat::F32);
    assert!(!resident.bound(&ffn).unwrap().is_empty());
    let placed = coordinator(&fixture);
    assert!(placed.bound(&ffn).unwrap().is_empty());
    assert!(placed.weight_slices().is_empty());
}

#[test]
fn a_block_over_a_packed_bank_without_a_layout_refuses_before_the_provider() {
    let fixture = routed_fixture();
    let mut operands = coordinator(&fixture);
    operands.bind_routed_provider(Arc::new(Unreached)).unwrap();
    let mut op = fixture.op.clone();
    op.gate_up_layout = None;
    let err = block_refusal(&operands, &op);
    assert!(err.contains("gate_up layout"), "{err}");
}
