//! A prepared image kept between executions, and the rule for using it
//! again (IDENTITY-002, I6).
//!
//! [`Vindex3Runtime`](super::Vindex3Runtime) prepares a component's operands
//! for every call and drops them after it. A runtime asked to stay resident
//! keeps the last image here. It is used again only when preparing now would
//! give the same [`ExecutionIdentity`]: the same model, the same edits in the
//! same order, the same realization pinned for every operand and the same
//! process arithmetic. The identity is worked out afresh for each call from
//! the source, the backend and the settings in force, and no operand is read
//! to do it. Nothing is invalidated by hand, so nothing can be forgotten.
//!
//! One image at a time. A change of model state drops the old one before the
//! new one is prepared, and an image a session still holds counts against the
//! budget, so the two together stay inside it.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};

use larql_vindex::format::vindex3::opplan::exec::accounting::ResidencyBudget;
use larql_vindex::format::vindex3::opplan::exec::backend::PlanBackend;
use larql_vindex::format::vindex3::opplan::exec::identity::{
    ExecutionIdentity, ModelAuthority, ProcessArithmetic,
};
use larql_vindex::format::vindex3::opplan::exec::operands::{OperandOverrides, OperandStore};
use larql_vindex::format::vindex3::opplan::exec::operands::{OperandSource, SourceStamp};
use larql_vindex::format::vindex3::opplan::exec::prepared::{
    select_realizations, select_realizations_within, ExecutionSlice, PreparedOperands,
};
use larql_vindex::format::vindex3::opplan::exec::realization::{
    RealizationRecord, SelectionReason,
};
use larql_vindex::format::vindex3::opplan::ComponentOpPlan;

use crate::error::InferenceError;

/// What residency has done for one runtime.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ResidencyReport {
    /// Digest of the held image's execution identity.
    pub held: Option<String>,
    /// Bytes the held image occupies.
    pub held_bytes: usize,
    /// Images prepared, and executions that used one already held.
    pub prepared: u64,
    pub reused: u64,
}

struct HeldImage {
    identity: ExecutionIdentity,
    stamp: SourceStamp,
    ops: Arc<PreparedOperands>,
}

#[derive(Default)]
struct Slot {
    held: Option<HeldImage>,
    /// Images dropped from the slot that a session may still be running on.
    released: Vec<(Weak<PreparedOperands>, usize)>,
    prepared: u64,
    reused: u64,
}

/// The resident image of one runtime. Never shared between runtimes.
pub(super) struct Resident {
    model: ModelAuthority,
    /// The most host memory prepared images may occupy together.
    physical_bytes: u64,
    slot: Mutex<Slot>,
}

impl Resident {
    pub(super) fn new(model: ModelAuthority, physical_bytes: u64) -> Self {
        Self {
            model,
            physical_bytes,
            slot: Mutex::default(),
        }
    }

    pub(super) fn report(&self) -> ResidencyReport {
        let slot = self.slot();
        ResidencyReport {
            held: slot.held.as_ref().map(|h| h.identity.digest()),
            held_bytes: slot.held.as_ref().map_or(0, |h| bytes_of(&h.ops)),
            prepared: slot.prepared,
            reused: slot.reused,
        }
    }

    /// The image for `store` under `overrides`: the held one when it is what
    /// preparing now would give, or a new one, which is then held.
    ///
    /// The slot stays locked while an image is prepared. A second caller
    /// waits and uses the result instead of preparing its own beside it.
    pub(super) fn image<B: PlanBackend + ?Sized>(
        &self,
        plan: &ComponentOpPlan,
        store: &OperandStore,
        overrides: Option<&OperandOverrides>,
        backend: &B,
    ) -> Result<Arc<PreparedOperands>, InferenceError> {
        let source = source_of(store, overrides);
        let mut slot = self.slot();
        if let Some(held) = &slot.held {
            let now = self.identity_now(plan, source, backend)?;
            if held.identity == now && held.stamp.same_store(&source.stamp()) {
                let ops = Arc::clone(&held.ops);
                if let Some(overrides) = overrides {
                    overrides.credit_reads_of(&ops)?;
                }
                slot.reused += 1;
                return Ok(ops);
            }
        }
        if let Some(old) = slot.held.take() {
            let bytes = bytes_of(&old.ops);
            slot.released.push((Arc::downgrade(&old.ops), bytes));
        }
        slot.released.retain(|(image, _)| image.strong_count() > 0);
        self.ensure_fits(plan, source, backend, &slot.released)?;
        let ops = PreparedOperands::load(plan, source, backend, ExecutionSlice::Full)?;
        let ops = Arc::new(ops);
        slot.prepared += 1;
        let identity = ExecutionIdentity::of(&ops, Some(self.model.clone()))?;
        identity.ensure_reusable(backend)?;
        // A replaced tensor that preparation did not read would be read later
        // from somewhere this image cannot vouch for, so such an image serves
        // its caller and is not kept.
        if overrides.is_none_or(|o| o.unread_patched().is_empty()) {
            slot.held = Some(HeldImage {
                identity,
                stamp: ops.source_stamp(),
                ops: Arc::clone(&ops),
            });
        } else {
            let bytes = bytes_of(&ops);
            slot.released.push((Arc::downgrade(&ops), bytes));
        }
        Ok(ops)
    }

    /// What preparing `source` now would be. Selection reads declarations
    /// only, so this costs no operand bytes.
    fn identity_now<B: PlanBackend + ?Sized>(
        &self,
        plan: &ComponentOpPlan,
        source: OperandSource<'_>,
        backend: &B,
    ) -> Result<ExecutionIdentity, InferenceError> {
        let slice = ExecutionSlice::Full;
        let records = select_realizations(plan, source, backend, &slice)?;
        Ok(ExecutionIdentity::from_records(
            &records,
            &slice,
            Some(self.model.clone()),
            source.edits(),
            ProcessArithmetic::current()?,
        ))
    }

    /// Refuse, before any operand is read, an image that does not fit beside
    /// the ones still in use.
    ///
    /// Selection under a budget can answer pressure with a cheaper
    /// realization. Here that is a refusal: a resident execution runs what an
    /// execution without residency would run, or it does not run.
    fn ensure_fits<B: PlanBackend + ?Sized>(
        &self,
        plan: &ComponentOpPlan,
        source: OperandSource<'_>,
        backend: &B,
        released: &[(Weak<PreparedOperands>, usize)],
    ) -> Result<(), InferenceError> {
        let in_use: usize = released.iter().map(|(_, bytes)| bytes).sum();
        let free = self.physical_bytes.saturating_sub(in_use as u64);
        let refused = |why: String| {
            InferenceError::Parse(format!(
                "the model does not fit the resident memory allowed: {} bytes allowed, {in_use} \
                 held by sessions still open. {why}",
                self.physical_bytes
            ))
        };
        let slice = ExecutionSlice::Full;
        let budget = ResidencyBudget::physical(free);
        let records = select_realizations_within(plan, source, backend, &slice, &budget)
            .map_err(|e| refused(e.to_string()))?;
        let moved = |r: &&RealizationRecord| r.selection.reason == SelectionReason::BudgetPolicy;
        match records.iter().find(moved) {
            None => Ok(()),
            Some(r) => Err(refused(format!(
                "`{}` would need another realization to fit, which may change results",
                r.planned.operand.tensor
            ))),
        }
    }

    /// A panic while preparing leaves the slot empty or holding a complete
    /// image, so a poisoned lock is safe to take.
    fn slot(&self) -> MutexGuard<'_, Slot> {
        self.slot.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

fn bytes_of(ops: &PreparedOperands) -> usize {
    ops.residency_census().total()
}

pub(super) fn source_of<'a>(
    store: &'a OperandStore,
    overrides: Option<&'a OperandOverrides>,
) -> OperandSource<'a> {
    match overrides {
        Some(overrides) => OperandSource::overlaid(store, overrides),
        None => store.into(),
    }
}
