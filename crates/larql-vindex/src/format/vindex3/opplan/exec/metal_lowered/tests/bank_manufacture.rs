//! The descriptor kernels read MXFP4, so a BF16 expert bank is quantised as
//! it is lowered. That is a manufactured representation like any other:
//! refused under a `stored` source, counted under `auto`.

use larql_compute_metal::MetalBackend;

use super::super::LoweredSession;
use crate::format::vindex3::inspect::inspect_container;
use crate::format::vindex3::opplan::exec::backend::{WeightFormat, WeightFormats};
use crate::format::vindex3::opplan::exec::operands::{OperandStore, RepresentationSource};
use crate::format::vindex3::opplan::exec::tests::gemma4::{closure, encoded, miniature_gemma4};

const CAPACITY: usize = 4;
/// Fused gate/up, and down.
const PROJECTIONS: usize = 2;

/// Lower the BF16-bank fixture under `source`: the outcome, how many
/// tensors were quantised, and how many banks the plan has.
fn lower(source: RepresentationSource) -> (Result<(), String>, u64, usize) {
    let dir = tempfile::tempdir().unwrap();
    miniature_gemma4(dir.path(), None);
    let container = encoded(dir.path());
    let inspection = inspect_container(container.path(), false).unwrap();
    let plan = closure(container.path()).plan.unwrap();
    let store = OperandStore::open_for(container.path(), &inspection, None, source).unwrap();
    let gpu = MetalBackend::new().expect("a Metal device and its shaders");
    // F16 matrices, so the banks are the only tensors quantised.
    let formats = WeightFormats::uniform(WeightFormat::F16);
    let mut keep = Vec::new();
    let lowered = LoweredSession::new(&gpu, &plan, &store, formats, CAPACITY, &mut keep)
        .map(|_| ())
        .map_err(|e| e.to_string());
    (lowered, store.runtime_quantised(), plan.layers.len())
}

#[test]
fn a_stored_source_refuses_to_quantise_a_bank_for_the_descriptor_path() {
    let (lowered, counted, _) = lower(RepresentationSource::Stored);
    let err = lowered.expect_err("the bank is stored BF16");
    assert!(
        err.contains("forbids manufacturing") && err.contains("gate_up_proj"),
        "{err}"
    );
    assert_eq!(counted, 0);
}

#[test]
fn an_auto_source_counts_every_bank_it_quantises() {
    let (lowered, counted, layers) = lower(RepresentationSource::Auto);
    lowered.expect("auto quantises at load");
    assert_eq!(counted, (layers * PROJECTIONS) as u64);
}
