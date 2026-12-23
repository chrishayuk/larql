//! A packed expert bank quantised on the way in is a manufactured
//! representation, exactly as a dense matrix quantised on the way in is:
//! counted under `auto`, refused under `stored`.
//!
//! The banks here are stored BF16. A load that keeps or widens them
//! manufactures nothing, and is the control for both halves.

use super::super::backend::WeightFormat;
use super::super::experts::FfnOperands;
use super::super::operands::{OperandStore, RepresentationSource};
use super::gemma4::{closure, encoded, miniature_gemma4};
use crate::error::VindexError;
use crate::format::vindex3::inspect::inspect_container;
use crate::format::vindex3::opplan::{ExpertBank, LayerFfn, OperandRef, RoutedFfnOp};

/// Fused gate/up, and down.
const PROJECTIONS: u64 = 2;

struct Bank {
    _source: tempfile::TempDir,
    container: tempfile::TempDir,
    op: RoutedFfnOp,
}

impl Bank {
    fn build() -> Self {
        let source = tempfile::tempdir().unwrap();
        miniature_gemma4(source.path(), None);
        let container = encoded(source.path());
        let plan = closure(container.path()).plan.expect("the fixture plans");
        let Some(LayerFfn::Hybrid(hybrid)) = &plan.layers[0].ffn else {
            panic!("the fixture's layer 0 is hybrid");
        };
        let op = hybrid.routed.clone();
        Self {
            _source: source,
            container,
            op,
        }
    }

    fn store(&self, source: RepresentationSource) -> OperandStore {
        let inspection = inspect_container(self.container.path(), false).unwrap();
        OperandStore::open_for(self.container.path(), &inspection, None, source).unwrap()
    }

    fn load(&self, store: &OperandStore, format: WeightFormat) -> Result<FfnOperands, VindexError> {
        FfnOperands::load(
            &LayerFfn::Routed(Box::new(self.op.clone())),
            store.into(),
            &|_: &OperandRef| Ok(format),
            format.into(),
            &|_: &OperandRef| Ok(format),
        )
    }

    fn gate_up_name(&self) -> &str {
        let ExpertBank::Packed { gate_up, .. } = &self.op.bank else {
            panic!("the fixture's bank is packed");
        };
        &gate_up.weights.tensor
    }
}

#[test]
fn a_stored_source_refuses_to_quantise_an_expert_bank() {
    let bank = Bank::build();
    for format in [WeightFormat::Mxfp4, WeightFormat::Nvfp4] {
        let store = bank.store(RepresentationSource::Stored);
        let err = bank
            .load(&store, format)
            .err()
            .unwrap_or_else(|| panic!("{format:?} must be refused"))
            .to_string();
        assert!(
            err.contains("forbids manufacturing") && err.contains(bank.gate_up_name()),
            "{format:?}: {err}"
        );
        assert_eq!(store.runtime_quantised(), 0);
    }
}

#[test]
fn an_auto_source_counts_each_quantised_bank_projection_once() {
    let bank = Bank::build();
    for format in [WeightFormat::Mxfp4, WeightFormat::Nvfp4] {
        let store = bank.store(RepresentationSource::Auto);
        bank.load(&store, format).expect("auto quantises at load");
        assert_eq!(store.runtime_quantised(), PROJECTIONS, "{format:?}");
        assert!(store
            .runtime_quantised_tensors()
            .iter()
            .any(|t| t == bank.gate_up_name()));
    }
}

#[test]
fn widening_a_stored_bank_manufactures_nothing() {
    let bank = Bank::build();
    let store = bank.store(RepresentationSource::Stored);
    bank.load(&store, WeightFormat::F32)
        .expect("a widened bank is the stored numbers");
    assert_eq!(store.runtime_quantised(), 0);
}
