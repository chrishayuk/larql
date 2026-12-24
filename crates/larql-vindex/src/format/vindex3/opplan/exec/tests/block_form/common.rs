//! Encode, plan and run one miniature.

use crate::format::vindex3::encode::encode_system;
use crate::format::vindex3::inspect::inspect_container;
use crate::format::vindex3::opplan::exec::backend::PlanBackend;
use crate::format::vindex3::opplan::exec::decode::DecodeSession;
use crate::format::vindex3::opplan::exec::kv::RowKvState;
use crate::format::vindex3::opplan::exec::operands::OperandStore;
use crate::format::vindex3::opplan::exec::prepared::ExecutionSlice;
use crate::format::vindex3::opplan::exec::production::ProductionBackend;
use crate::format::vindex3::opplan::exec::reference::ReferenceBackend;
use crate::format::vindex3::opplan::exec::{execute_plan, execute_slice_in};
use crate::format::vindex3::opplan::{plan_component_ops, ComponentOpPlan, LayerPlan};
use crate::format::vindex3::plan::plan_system;
use larql_models::inventory::{build_inventory, ArchitectureInventory};

pub(super) const COMPONENT: &str = "target";
/// f32 execution against an f64 forward.
pub(super) const PARITY_TOLERANCE: f32 = 1e-5;
/// How far past the tolerance a deliberate mistake must land.
pub(super) const VISIBLE: f32 = 20.0;

pub(super) fn named(dir: &std::path::Path) -> [(String, ArchitectureInventory); 1] {
    [(COMPONENT.to_string(), build_inventory(dir).unwrap())]
}

/// A miniature, encoded and planned.
pub(super) struct Encoded<M> {
    pub model: M,
    pub plan: ComponentOpPlan,
    pub store: OperandStore,
    /// The store maps files in here.
    _container: tempfile::TempDir,
}

pub(super) fn encoded<M>(write: impl FnOnce(&std::path::Path) -> M) -> Encoded<M> {
    let checkpoint = tempfile::tempdir().unwrap();
    let model = write(checkpoint.path());
    let Encoded {
        plan,
        store,
        _container,
        ..
    } = encoded_from(checkpoint.path());
    Encoded {
        model,
        plan,
        store,
        _container,
    }
}

/// A checkpoint already on disk, encoded and planned.
pub(super) fn encoded_from(checkpoint: &std::path::Path) -> Encoded<()> {
    let container = tempfile::tempdir().unwrap();
    encode_system(&named(checkpoint), container.path()).unwrap();
    let inspection = inspect_container(container.path(), false).unwrap();
    let outcome = plan_component_ops(&inspection, container.path(), COMPONENT).unwrap();
    assert!(outcome.closed(), "defects: {:?}", outcome.defects);
    Encoded {
        model: (),
        plan: outcome.plan.unwrap(),
        store: OperandStore::open(container.path(), &inspection).unwrap(),
        _container: container,
    }
}

/// Encode a miniature that must be refused, and return the refusal.
pub(super) fn refusal<M>(write: impl FnOnce(&std::path::Path) -> M) -> String {
    let checkpoint = tempfile::tempdir().unwrap();
    write(checkpoint.path());
    let container = tempfile::tempdir().unwrap();
    encode_system(&named(checkpoint.path()), container.path())
        .unwrap_err()
        .to_string()
}

/// The declarations that block a miniature's plan, each under its own name.
pub(super) fn blockers<M>(write: impl FnOnce(&std::path::Path) -> M) -> Vec<String> {
    let checkpoint = tempfile::tempdir().unwrap();
    write(checkpoint.path());
    let system = plan_system(&named(checkpoint.path()));
    assert!(!system.admissible, "nothing blocks this plan");
    system
        .artifacts
        .iter()
        .flat_map(|artifact| &artifact.findings)
        .filter(|finding| finding.blocks())
        .map(|finding| finding.subject.clone())
        .collect()
}

impl<M> Encoded<M> {
    pub(super) fn batch<B: PlanBackend>(&self, backend: &B, tokens: &[u32]) -> Vec<f32> {
        let shares = |layer: &LayerPlan| layer.attention.shared_kv().is_some();
        let trace = if self.plan.layers.iter().any(shares) {
            let state = Box::new(RowKvState::default());
            let slice = ExecutionSlice::Full;
            execute_slice_in(&self.plan, &self.store, tokens, backend, slice, state)
        } else {
            execute_plan(&self.plan, &self.store, tokens, backend)
        };
        trace.unwrap().logits.unwrap()
    }

    pub(super) fn session<'a, B: PlanBackend>(&'a self, backend: &'a B) -> DecodeSession<'a, B> {
        let state = Box::new(RowKvState::default());
        DecodeSession::new(&self.plan, &self.store, backend, state).unwrap()
    }

    /// The last position's logits by every way this build runs a stack:
    /// the whole-prompt traversal on both executors, one token at a time,
    /// and a prefilled block.
    pub(super) fn every_way(&self, tokens: &[u32]) -> Vec<(&'static str, Vec<f32>)> {
        let reference = ReferenceBackend;
        let production = ProductionBackend::new();
        let mut stepped = Vec::new();
        let mut session = self.session(&reference);
        for &token in tokens {
            stepped = session.step(token).unwrap().logits.unwrap();
        }
        let mut block = self.session(&production);
        vec![
            ("reference batch", self.batch(&reference, tokens)),
            ("production batch", self.batch(&production, tokens)),
            ("decode", stepped),
            ("block", block.step_many(tokens).unwrap().logits.unwrap()),
        ]
    }

    /// Hold every way of running to `want`.
    pub(super) fn assert_matches(&self, tokens: &[u32], want: &[f32]) {
        for (name, got) in self.every_way(tokens) {
            let drift = max_abs_diff(want, &got);
            assert!(drift < PARITY_TOLERANCE, "{name} drifts by {drift}");
        }
    }
}

pub(super) fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

/// The mistake moves the answer far enough that parity excludes it.
pub(super) fn assert_visible(mistake: &str, right: &[f32], wrong: &[f32]) {
    let moved = max_abs_diff(right, wrong);
    assert!(
        moved > VISIBLE * PARITY_TOLERANCE,
        "{mistake} moves the logits by only {moved}"
    );
}
