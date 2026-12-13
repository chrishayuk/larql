//! The V3 mutation overlay — logical edits over a read-only container.
//!
//! V3-LQL-3B: a VINDEX3 container is immutable on disk ("the bytes
//! executed are the bytes stored" is a construction-level property of
//! the format). Mutation therefore lives in an overlay addressed by
//! **semantic identity** — entity-keyed KNN entries today, feature-slot
//! overrides when the compose rung lands — never by byte offsets, so
//! an edit survives repacking or an alternative physical layout.
//!
//! The overlay speaks the same logical patch language as VINDEX2
//! ([`VindexPatch`] / [`PatchOp`]): one `.vlp` file applies to either
//! format, and the V2 semantics are the contract — all-or-nothing
//! apply, removal rebuilds by replaying the remaining patch list
//! (mirroring `PatchedVindex::rebuild_overrides`, session state
//! included in the reset).
//!
//! Feature-slot state (V3-LQL-3B rung 2) carries the V2 tombstone
//! contract verbatim (`PatchedVindex`, review 2026-07-30 M6): DELETE
//! pins a `None` meta override *and* tombstones the slot; a later
//! UPDATE resurrects it, and every read path — `feature_meta`, the
//! gate scan, WALK — must agree about the slot's existence.
//!
//! Since the compose rung, vector-bearing operations (compose
//! installs) apply too: gate/up rows and down columns land in the
//! overlay and reach execution through the operand-source seam
//! (`KnowledgeOverlay::operand_overrides` → `OperandSource`), so a compose patch
//! alters what the program computes without touching the container.
//! Stored-weight ops reach execution through the same seam as whole-tensor
//! replacements (`super::live_weights`).

use crate::format::vindex3::weight_patch::{
    check_element_count, LowRankColumnsOp, StructuredWeightOp, WeightDeltaOp, WeightOp,
    WeightOpRef, WeightPatchError,
};
use std::collections::{HashMap, HashSet};

use crate::error::VindexError;
use crate::format::vindex3::opplan::exec::operands::{OperandEdit, OperandOverrides};
use crate::format::vindex3::opplan::{ComponentOpPlan, LayerFfn};
use crate::index::types::{FeatureMeta, DEFAULT_C_SCORE};
use crate::patch::format::{decode_gate_vector, PatchOp, VindexPatch};
use crate::patch::knn_store::KnnStore;

use super::KnowledgeView;

/// Logical mutation state over one bound VINDEX3 container.
#[derive(Default)]
pub struct KnowledgeOverlay {
    /// Entity-keyed retrieval entries (Architecture B). Shared store
    /// type with V2 — same logical semantics, same `knn_store.bin`
    /// persistence format.
    pub knn_store: KnnStore,
    /// The L0 knowledge the bound container itself carries (its `knn_store.bin`), as it stood when the
    /// container was bound. It is the container's meaning, not an edit: only a difference from it is session
    /// state, and removing a patch replays over it. Set by [`Self::bind_base_knn`].
    pub(super) base_knn: KnnStore,
    /// The session journal (FACT-ID-1): every knowledge op the session applied
    /// to this overlay directly, outside `try_apply_patch`, in order. Cleared
    /// with the rest of the session state by `remove_patch`. See
    /// [`super::journal`].
    pub(super) session_ops: Vec<(usize, PatchOp)>,
    /// Patches applied to this session, in application order.
    pub patches: Vec<VindexPatch>,
    /// Feature-meta overrides: `Some(meta)` replaces the base view's
    /// annotation, a pinned `None` (from DELETE) hides it.
    pub(super) overrides_meta: HashMap<(usize, usize), Option<FeatureMeta>>,
    /// Tombstoned feature slots — excluded from every read path until
    /// an UPDATE resurrects them.
    pub(super) deleted: HashSet<(usize, usize)>,
    /// Compose-install vector state (V3-LQL-3B compose): per-slot gate
    /// and up **rows** and down **columns**, in f32. Browse merges the
    /// gate rows into its scan; execution observes all three through
    /// the operand-source seam ([`Self::operand_overrides`]).
    pub(super) overrides_gate: HashMap<(usize, usize), Vec<f32>>,
    pub(super) overrides_up: HashMap<(usize, usize), Vec<f32>>,
    pub(super) overrides_down: HashMap<(usize, usize), Vec<f32>>,
    /// Stored-weight edits staged directly in the session, outside any
    /// patch. Each is bound to the container it was staged against.
    /// `remove_patch` leaves these alone: it replays only the patch list.
    weight_session: Vec<WeightOp>,
    /// What execution runs for the stored-weight ops in effect — see [`super::live_weights`]. Stale whenever
    /// the op set may have changed since it was built.
    pub(super) live: super::live_weights::LiveWeightState,
}

impl KnowledgeOverlay {
    pub fn new() -> Self {
        Self::default()
    }

    /// Tombstone a feature slot (V2's `PatchedVindex::delete_feature`
    /// contract: pin a `None` meta AND record the tombstone, so the
    /// meta path and the gate-scan path agree the slot is gone).
    pub fn delete_feature(&mut self, layer: usize, feature: usize) {
        let key = (layer, feature);
        self.overrides_meta.insert(key, None);
        self.deleted.insert(key);
        // A composed slot is its gate, up and down vectors together. All
        // three go: execution reads each on its own, so an up or down left
        // behind would run against the stored gate.
        self.overrides_gate.remove(&key);
        self.overrides_up.remove(&key);
        self.overrides_down.remove(&key);
    }

    /// Override a feature's metadata; a prior tombstone on the slot is
    /// cleared (resurrection — updating a feature implies it exists).
    pub fn update_feature_meta(&mut self, layer: usize, feature: usize, meta: FeatureMeta) {
        let key = (layer, feature);
        self.overrides_meta.insert(key, Some(meta));
        self.deleted.remove(&key);
    }

    /// Install a compose slot: gate row + annotation, resurrecting a
    /// tombstoned slot (V2's `PatchedVindex::insert_feature` contract).
    pub fn insert_feature(
        &mut self,
        layer: usize,
        feature: usize,
        gate: Vec<f32>,
        meta: FeatureMeta,
    ) {
        let key = (layer, feature);
        self.overrides_meta.insert(key, Some(meta));
        self.deleted.remove(&key);
        if !gate.is_empty() {
            self.overrides_gate.insert(key, gate);
        }
    }

    /// Replace a composed slot's gate row without touching its
    /// annotation — the refine pass's write-back (V2's
    /// `set_gate_override`).
    pub fn set_gate_vector(&mut self, layer: usize, feature: usize, gate: Vec<f32>) {
        self.overrides_gate.insert((layer, feature), gate);
    }

    pub fn set_up_vector(&mut self, layer: usize, feature: usize, up: Vec<f32>) {
        self.overrides_up.insert((layer, feature), up);
    }

    pub fn set_down_vector(&mut self, layer: usize, feature: usize, down: Vec<f32>) {
        self.overrides_down.insert((layer, feature), down);
    }

    /// One slot's overridden gate row, when present.
    pub fn gate_override_at(&self, layer: usize, feature: usize) -> Option<&[f32]> {
        self.overrides_gate
            .get(&(layer, feature))
            .map(Vec::as_slice)
    }

    /// One slot's overridden up row, when present.
    pub fn up_override_at(&self, layer: usize, feature: usize) -> Option<&[f32]> {
        self.overrides_up.get(&(layer, feature)).map(Vec::as_slice)
    }

    /// One slot's overridden down column, when present.
    pub fn down_override_at(&self, layer: usize, feature: usize) -> Option<&[f32]> {
        self.overrides_down
            .get(&(layer, feature))
            .map(Vec::as_slice)
    }

    /// The overridden gate rows at one layer — browse merges these
    /// into its scan the way V2's `GateOverlay` merge does.
    pub fn gate_overrides_at(&self, layer: usize) -> Vec<(usize, &[f32])> {
        self.overrides_gate
            .iter()
            .filter(|((l, _), _)| *l == layer)
            .map(|((_, f), v)| (*f, v.as_slice()))
            .collect()
    }

    /// Slot-state override count — V2's `num_overrides` semantics
    /// (meta and vector overrides; NOT the KNN store, which is L0
    /// knowledge a container legitimately carries as `knn_store.bin`).
    pub fn num_overrides(&self) -> usize {
        let mut keys: std::collections::BTreeSet<(usize, usize)> =
            self.overrides_meta.keys().copied().collect();
        keys.extend(self.overrides_gate.keys());
        keys.extend(self.overrides_up.keys());
        keys.extend(self.overrides_down.keys());
        keys.len()
    }

    /// Overlay state a clean-container bake cannot represent: V3
    /// annotations are DERIVED from weights (`embed · feature_down`),
    /// so a tombstone or a meta-only relabel (an UPDATE that changed
    /// no vectors) has no physical form in a compiled container —
    /// they live as overlay/patch state only. COMPILE refuses while
    /// any exist rather than silently dropping them.
    pub fn bake_blockers(&self) -> Vec<String> {
        let mut blockers: Vec<String> = self
            .deleted
            .iter()
            .map(|(l, f)| format!("tombstone at ({l},{f})"))
            .collect();
        for (&(l, f), meta) in &self.overrides_meta {
            let has_vectors = self.overrides_gate.contains_key(&(l, f))
                || self.overrides_up.contains_key(&(l, f))
                || self.overrides_down.contains_key(&(l, f));
            if meta.is_some() && !has_vectors && !self.deleted.contains(&(l, f)) {
                blockers.push(format!("meta-only override at ({l},{f})"));
            }
        }
        blockers.sort();
        blockers
    }

    /// Whether any compose vector state exists — execution only takes
    /// the overlaid path while this is true.
    pub fn has_vector_state(&self) -> bool {
        !self.overrides_gate.is_empty()
            || !self.overrides_up.is_empty()
            || !self.overrides_down.is_empty()
    }

    /// V2's free-slot rule (`PatchedVindex::find_free_feature`): first
    /// preference a slot with no base metadata and no overlay claim;
    /// else the weakest-`c_score` unclaimed slot. A pinned-`None` meta
    /// (tombstone) leaves the slot free.
    pub fn find_free_feature(&self, view: &KnowledgeView, layer: usize) -> Option<usize> {
        let n = view.num_features(layer);
        if n == 0 {
            return None;
        }
        let taken_by_overlay = |i: usize| -> bool {
            self.overrides_gate.contains_key(&(layer, i))
                || matches!(self.overrides_meta.get(&(layer, i)), Some(Some(_)))
        };
        for i in 0..n {
            if view.feature_meta(layer, i).is_none() && !taken_by_overlay(i) {
                return Some(i);
            }
        }
        let mut weakest: Option<(usize, f32)> = None;
        for i in 0..n {
            if taken_by_overlay(i) {
                continue;
            }
            let Some(meta) = view.feature_meta(layer, i) else {
                continue;
            };
            if weakest.is_none_or(|(_, score)| meta.c_score < score) {
                weakest = Some((i, meta.c_score));
            }
        }
        weakest.map(|(i, _)| i)
    }

    /// Derive the executor-facing operand edits from the compose state:
    /// gate/up rows and down columns mapped onto the plan's own FFN
    /// operand identities. Fails closed on a layer whose FFN the
    /// overlay cannot yet address (routed/MoE — a later role rung).
    pub fn operand_overrides(
        &self,
        plan: &ComponentOpPlan,
    ) -> Result<OperandOverrides, VindexError> {
        let mut overrides = OperandOverrides::new();
        // Deterministic derivation order (HashMap iteration is not).
        let keys: std::collections::BTreeSet<(usize, usize)> = self
            .overrides_gate
            .keys()
            .chain(self.overrides_up.keys())
            .chain(self.overrides_down.keys())
            .copied()
            .collect();

        for (layer, feature) in keys {
            let key = (layer, feature);
            let (gate, up, down) = (
                self.overrides_gate.get(&key),
                self.overrides_up.get(&key),
                self.overrides_down.get(&key),
            );
            let layer_plan = plan.layers.get(layer).ok_or_else(|| {
                VindexError::Parse(format!("overlay addresses layer {layer} beyond the plan"))
            })?;
            let Some(LayerFfn::Dense(ffn)) = &layer_plan.ffn else {
                return Err(VindexError::Parse(format!(
                    "layer {layer} is routed — compose installs on MoE layers are a later                      role rung"
                )));
            };
            if let Some(gate) = gate {
                let target = ffn.gate.as_ref().unwrap_or(&ffn.up);
                overrides.push(
                    target,
                    OperandEdit::Row {
                        index: feature,
                        values: gate.clone(),
                    },
                );
            }
            if let Some(up) = up {
                overrides.push(
                    &ffn.up,
                    OperandEdit::Row {
                        index: feature,
                        values: up.clone(),
                    },
                );
            }
            if let Some(down) = down {
                overrides.push(
                    &ffn.down,
                    OperandEdit::Column {
                        index: feature,
                        values: down.clone(),
                    },
                );
            }
        }
        Ok(overrides)
    }

    /// Resolve a slot's metadata over the base view's answer — V2's
    /// exact read rule: an override wins (its pinned `None` hides the
    /// slot), a bare tombstone hides it, otherwise the base answers.
    pub fn resolve_feature_meta(
        &self,
        layer: usize,
        feature: usize,
        base: Option<FeatureMeta>,
    ) -> Option<FeatureMeta> {
        let key = (layer, feature);
        if let Some(override_meta) = self.overrides_meta.get(&key) {
            return override_meta.clone();
        }
        if self.deleted.contains(&key) {
            return None;
        }
        base
    }

    /// Whether the slot is currently tombstoned.
    pub fn is_tombstoned(&self, layer: usize, feature: usize) -> bool {
        self.deleted.contains(&(layer, feature))
    }

    /// How many slots are tombstoned at `layer` — the exact oversample
    /// a gate scan needs to stay full after filtering.
    pub fn tombstones_at(&self, layer: usize) -> usize {
        self.deleted.iter().filter(|&&(l, _)| l == layer).count()
    }

    /// Whether any feature-slot state exists (meta overrides or
    /// tombstones) — lets read paths skip the merge entirely.
    pub fn has_feature_state(&self) -> bool {
        !self.overrides_meta.is_empty() || !self.deleted.is_empty()
    }

    /// Apply the overlay onto one layer's full annotation vector
    /// (`feature_metas`-shaped reads).
    pub fn apply_meta_overrides(&self, layer: usize, metas: &mut [Option<FeatureMeta>]) {
        for (feature, slot) in metas.iter_mut().enumerate() {
            let key = (layer, feature);
            if let Some(override_meta) = self.overrides_meta.get(&key) {
                *slot = override_meta.clone();
            } else if self.deleted.contains(&key) {
                *slot = None;
            }
        }
    }

    /// Apply a patch, all-or-nothing: on `Err` no overlay state has
    /// been touched and the patch is not recorded. Errors when an
    /// embedded vector fails to decode, or when a stored-weight edit is
    /// not intact or conflicts with one already in effect.
    ///
    /// This overlay holds no base, so it cannot check the patch against
    /// the container. The caller does that first, with
    /// [`VindexPatch::check_base_model`] and
    /// [`VindexPatch::check_geometry`]; `APPLY PATCH` is the one caller.
    pub fn try_apply_patch(&mut self, patch: VindexPatch) -> Result<(), VindexError> {
        validate_v3_patch(&patch)?;
        self.check_weight_conflicts(&patch)?;
        self.apply_unchecked(&patch);
        self.patches.push(patch);
        self.invalidate_live_weights();
        Ok(())
    }

    /// Every stored-weight edit in effect, with where it came from: the
    /// applied patches in order, then the session's direct edits.
    pub fn weight_ops(&self) -> Vec<(String, WeightOpRef<'_>)> {
        let mut out = Vec::new();
        for p in &self.patches {
            for op in &p.operations {
                let Some(held) = op.weight_op() else {
                    continue;
                };
                out.push((
                    p.description
                        .clone()
                        .unwrap_or_else(|| "(unnamed patch)".into()),
                    held,
                ));
            }
        }
        out.extend(
            self.weight_session
                .iter()
                .map(|w| ("this session".to_string(), w.as_ref())),
        );
        out
    }

    /// Number of stored-weight elements currently edited by delta ops. A structured op names columns,
    /// not elements; see [`Self::structured_op_count`].
    pub fn weight_edit_count(&self) -> usize {
        self.weight_ops()
            .iter()
            .map(|(_, w)| match w {
                WeightOpRef::Delta(d) => d.edits.len(),
                WeightOpRef::Structured(_) | WeightOpRef::LowRankColumns(_) => 0,
            })
            .sum()
    }

    /// Whether `tensor` compiles as an operation target: an `add_low_rank_columns` op in effect names it, so
    /// the whole tensor is recorded by its operations and the element limit does not bound it.
    pub fn is_operation_target(&self, tensor: &str) -> bool {
        self.weight_ops()
            .iter()
            .any(|(_, w)| matches!(w, WeightOpRef::LowRankColumns(_)) && w.tensor() == tensor)
    }

    /// What to tell the author of a `remove_direction` op on `tensor` that changes `elements` elements, when
    /// a compile of what is in effect now would refuse it: a tensor edited only by removals compiles as a list
    /// of elements, which [`check_element_count`] bounds. `None` when it fits, or when the tensor is already
    /// an operation target.
    ///
    /// A notice and never a refusal. Whether the op compiles depends on the whole set compiled with it, in
    /// any order, so only the compile can refuse it.
    pub fn element_form_notice(&self, tensor: &str, elements: usize) -> Option<String> {
        let over = check_element_count(elements).err()?;
        (!self.is_operation_target(tensor)).then(|| {
            format!(
                "{over}; a compile refuses this unless an add_low_rank_columns op on `{tensor}` is \
                 compiled with it, in either order"
            )
        })
    }

    /// Number of structured stored-weight ops in effect, of any kind.
    pub fn structured_op_count(&self) -> usize {
        self.weight_ops()
            .iter()
            .filter(|(_, w)| w.structured_columns().is_some())
            .count()
    }

    /// Whether any stored-weight op, of either form, is in effect.
    pub fn has_weight_ops(&self) -> bool {
        !self.weight_ops().is_empty()
    }

    /// Stage a stored-weight edit directly in the session. Refused if any
    /// of its elements is already edited, by a patch or by the session:
    /// edits to one element are not composed, so staging twice can never
    /// double an edit.
    pub fn stage_weight_op(&mut self, op: WeightDeltaOp) -> Result<(), WeightPatchError> {
        self.stage(WeightOp::Delta(op))
    }

    /// Stage a structured op directly in the session. Refused if any column it writes is already written
    /// by a structured op, or if its tensor is already edited by a delta op.
    pub fn stage_structured_op(&mut self, op: StructuredWeightOp) -> Result<(), WeightPatchError> {
        self.stage(WeightOp::Structured(op))
    }

    /// Stage an `add_low_rank_columns` op directly in the session, under the same rule as
    /// [`Self::stage_structured_op`].
    pub fn stage_low_rank_columns_op(
        &mut self,
        op: LowRankColumnsOp,
    ) -> Result<(), WeightPatchError> {
        self.stage(WeightOp::LowRankColumns(op))
    }

    /// Drop every stored-weight op staged directly in the session and return how many there were. Ops carried
    /// by applied patches are untouched: they are removed with their patch.
    pub fn discard_session_weight_ops(&mut self) -> usize {
        let discarded = std::mem::take(&mut self.weight_session).len();
        self.invalidate_live_weights();
        discarded
    }

    fn stage(&mut self, op: WeightOp) -> Result<(), WeightPatchError> {
        op.as_ref().check_intact()?;
        self.conflict_with_existing(&[op.as_ref()])?;
        self.weight_session.push(op);
        self.invalidate_live_weights();
        Ok(())
    }

    /// Bind the L0 knowledge the container carries. It becomes both the store in effect and the baseline
    /// [`Self::knn_edited`] measures against.
    pub fn bind_base_knn(&mut self, store: KnnStore) {
        self.base_knn = store.clone();
        self.knn_store = store;
    }

    /// Whether the retrieval store differs from what the bound container carries: a KNN insert or delete, made
    /// directly or by an applied patch.
    pub fn knn_edited(&self) -> bool {
        !self.knn_store.same_entries(&self.base_knn)
    }

    /// Whether the session holds any retrieval or slot edit besides weight edits. Knowledge the bound container
    /// already carries is not an edit.
    pub fn has_knowledge_state(&self) -> bool {
        self.num_overrides() > 0 || self.knn_edited() || !self.deleted.is_empty()
    }

    /// Whether the session holds any edit at all, of knowledge or of stored weights: anything a statement that
    /// writes the bound container's meaning unchanged would lose.
    pub fn has_pending_edits(&self) -> bool {
        self.has_knowledge_state() || self.has_weight_ops()
    }

    fn check_weight_conflicts(&self, patch: &VindexPatch) -> Result<(), WeightPatchError> {
        let ops: Vec<WeightOpRef<'_>> = patch
            .operations
            .iter()
            .filter_map(PatchOp::weight_op)
            .collect();
        if ops.is_empty() {
            return Ok(());
        }
        let name = patch
            .description
            .clone()
            .unwrap_or_else(|| "this patch".into());
        // Within the patch itself first, then against everything in effect.
        for (i, a) in ops.iter().enumerate() {
            for earlier in &ops[..i] {
                a.check_disjoint(*earlier, &name)?;
            }
        }
        self.conflict_with_existing(&ops)
    }

    fn conflict_with_existing(&self, ops: &[WeightOpRef<'_>]) -> Result<(), WeightPatchError> {
        for (by, existing) in self.weight_ops() {
            for op in ops {
                op.check_disjoint(existing, &by)?;
            }
        }
        Ok(())
    }

    /// Remove a previously applied patch and rebuild the overlay by
    /// replaying the remaining patch list over what the container
    /// carries — V2's removal contract: session-added knowledge state
    /// outside a patch is reset too. The container's own L0 knowledge
    /// is kept, and so are stored-weight edits staged in the session.
    pub fn remove_patch(&mut self, index: usize) {
        if index >= self.patches.len() {
            return;
        }
        self.patches.remove(index);
        self.invalidate_live_weights();
        self.knn_store = self.base_knn.clone();
        self.session_ops.clear();
        self.overrides_meta.clear();
        self.deleted.clear();
        self.overrides_gate.clear();
        self.overrides_up.clear();
        self.overrides_down.clear();
        let patches = std::mem::take(&mut self.patches);
        for patch in patches {
            self.apply_unchecked(&patch);
            self.patches.push(patch);
        }
    }

    fn apply_unchecked(&mut self, patch: &VindexPatch) {
        for op in &patch.operations {
            match op {
                PatchOp::InsertKnn {
                    layer,
                    entity,
                    relation,
                    target,
                    target_id,
                    confidence,
                    key_vector_b64,
                } => {
                    if let Ok(key_vec) = decode_gate_vector(key_vector_b64) {
                        self.knn_store.add(
                            *layer,
                            key_vec,
                            *target_id,
                            target.clone(),
                            entity.clone(),
                            relation.clone(),
                            confidence.unwrap_or(1.0),
                        );
                    }
                }
                PatchOp::DeleteKnn { entity } => {
                    self.knn_store.remove_by_entity(entity);
                }
                PatchOp::DeleteKnnFact { .. } | PatchOp::UpdateKnnFact { .. } => {
                    self.knn_store.apply_fact_op(op);
                }
                // Stored-weight edits have no slot state: they are read back
                // from the patch list by `weight_ops`, written into a new
                // container by COMPILE, and executed meanwhile through the
                // live view built from that list (`live_weights`).
                PatchOp::WeightDelta(_)
                | PatchOp::StructuredWeight(_)
                | PatchOp::LowRankColumnsWeight(_) => {}
                PatchOp::Delete { layer, feature, .. } => {
                    self.delete_feature(*layer, *feature);
                }
                // V2's Update resolution (overlay_apply) verbatim:
                // carried vectors land in the overlay, a carried meta
                // becomes the override, and the resurrect rule drops a
                // pinned `None` only when this Update carries no
                // replacement meta.
                PatchOp::Update {
                    layer,
                    feature,
                    down_meta,
                    gate_vector_b64,
                    up_vector_b64,
                    down_vector_b64,
                } => {
                    let key = (*layer, *feature);
                    if let Some(b64) = gate_vector_b64 {
                        if let Ok(vec) = decode_gate_vector(b64) {
                            self.overrides_gate.insert(key, vec);
                        }
                    }
                    if let Some(b64) = up_vector_b64 {
                        if let Ok(vec) = decode_gate_vector(b64) {
                            self.overrides_up.insert(key, vec);
                        }
                    }
                    if let Some(b64) = down_vector_b64 {
                        if let Ok(vec) = decode_gate_vector(b64) {
                            self.overrides_down.insert(key, vec);
                        }
                    }
                    if let Some(dm) = down_meta {
                        let meta = FeatureMeta {
                            top_token: dm.top_token.clone(),
                            top_token_id: dm.top_token_id,
                            c_score: dm.c_score,
                            top_k: vec![larql_models::TopKEntry {
                                token: dm.top_token.clone(),
                                token_id: dm.top_token_id,
                                logit: dm.c_score,
                            }],
                        };
                        self.overrides_meta.insert(key, Some(meta));
                    }
                    if self.deleted.remove(&key)
                        && matches!(self.overrides_meta.get(&key), Some(None))
                    {
                        self.overrides_meta.remove(&key);
                    }
                }
                // V2's Insert resolution (`overlay_apply`): meta from
                // `down_meta` when carried, else synthesised from the
                // op's target/confidence; vectors land in the overlay.
                // (V2 splits up/down onto the base index so COMPILE can
                // hard-link gate_vectors.bin — a physical-bake concern
                // V3 does not have; all three live in the overlay
                // here, resolved through the operand-source seam.)
                PatchOp::Insert {
                    layer,
                    feature,
                    target,
                    confidence,
                    gate_vector_b64,
                    up_vector_b64,
                    down_vector_b64,
                    down_meta,
                    ..
                } => {
                    let key = (*layer, *feature);
                    let meta = if let Some(dm) = down_meta {
                        FeatureMeta {
                            top_token: dm.top_token.clone(),
                            top_token_id: dm.top_token_id,
                            c_score: dm.c_score,
                            top_k: vec![larql_models::TopKEntry {
                                token: dm.top_token.clone(),
                                token_id: dm.top_token_id,
                                logit: dm.c_score,
                            }],
                        }
                    } else {
                        FeatureMeta {
                            top_token: target.clone(),
                            top_token_id: 0,
                            c_score: confidence.unwrap_or(DEFAULT_C_SCORE),
                            top_k: vec![],
                        }
                    };
                    self.overrides_meta.insert(key, Some(meta));
                    self.deleted.remove(&key);
                    if let Some(b64) = gate_vector_b64 {
                        if let Ok(vec) = decode_gate_vector(b64) {
                            self.overrides_gate.insert(key, vec);
                        }
                    }
                    if let Some(b64) = up_vector_b64 {
                        if let Ok(vec) = decode_gate_vector(b64) {
                            self.overrides_up.insert(key, vec);
                        }
                    }
                    if let Some(b64) = down_vector_b64 {
                        if let Ok(vec) = decode_gate_vector(b64) {
                            self.overrides_down.insert(key, vec);
                        }
                    }
                }
            }
        }
    }
}

/// Check every operation is representable on the V3 overlay and every
/// embedded vector decodes, before any state changes.
fn validate_v3_patch(patch: &VindexPatch) -> Result<(), VindexError> {
    for (i, op) in patch.operations.iter().enumerate() {
        match op {
            PatchOp::InsertKnn { key_vector_b64, .. } => {
                decode_gate_vector(key_vector_b64).map_err(|e| {
                    VindexError::Parse(format!("patch op {i}: corrupt key_vector_b64: {e}"))
                })?;
            }
            PatchOp::DeleteKnn { .. }
            | PatchOp::DeleteKnnFact { .. }
            | PatchOp::UpdateKnnFact { .. }
            | PatchOp::Delete { .. } => {}
            PatchOp::WeightDelta(_)
            | PatchOp::StructuredWeight(_)
            | PatchOp::LowRankColumnsWeight(_) => {
                op.weight_op()
                    .expect("a stored-weight op")
                    .check_intact()
                    .map_err(|e| VindexError::Parse(format!("patch op {i}: {e}")))?;
            }
            PatchOp::Update {
                gate_vector_b64,
                up_vector_b64,
                down_vector_b64,
                ..
            }
            | PatchOp::Insert {
                gate_vector_b64,
                up_vector_b64,
                down_vector_b64,
                ..
            } => {
                for (field, b64) in [
                    ("gate_vector_b64", gate_vector_b64),
                    ("up_vector_b64", up_vector_b64),
                    ("down_vector_b64", down_vector_b64),
                ] {
                    if let Some(b64) = b64 {
                        decode_gate_vector(b64).map_err(|e| {
                            VindexError::Parse(format!("patch op {i}: corrupt {field}: {e}"))
                        })?;
                    }
                }
            }
        }
    }
    Ok(())
}
