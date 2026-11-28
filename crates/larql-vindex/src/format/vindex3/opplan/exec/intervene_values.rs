//! V3-INTERVENE-3: what ONE source position supplies to ONE KV head,
//! changed where the model stores it, without touching where any head
//! looks.
//!
//! A value-row intervention is a declared object: an address `(layer,
//! kv_head, positions)`, a kind (`Zero`, `Replace(v)`) and, for
//! `Replace`, a vector provenance with a checked hash (V3-INTERVENE-1's
//! vocabulary). At each declared source position it changes the
//! `kv_head` slice of the V row that position's own step produced,
//! after the step and before the row enters the KV cache (V1). The
//! source position's own read has already happened; every later
//! position reads the changed row. Queries, keys and softmax weights at
//! the layer are untouched, so the intervention separates what a head
//! FINDS (QK) from what it READS (OV).
//! `docs/v3-intervene-3-source-value.md` is the contract.

use std::collections::{BTreeMap, BTreeSet};

use sha2::{Digest, Sha256};

use super::super::ComponentOpPlan;
use super::intervene::{vector_sha256, VectorProvenance};
use super::prepared::PreparedOperands;
use crate::error::VindexError;

/// What a value-row intervention does to the cached row slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ValueRowKind {
    /// The slice becomes zero.
    Zero,
    /// The slice becomes a declared `head_dim`-wide vector.
    Replace,
}

impl ValueRowKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Zero => "zero",
            Self::Replace => "replace",
        }
    }
}

/// One declared change to one KV head's V row, at declared source positions.
#[derive(Debug, Clone, PartialEq)]
pub struct ValueRowIntervention {
    layer: usize,
    kv_head: usize,
    positions: BTreeSet<usize>,
    kind: ValueRowKind,
    vector: Option<Vec<f32>>,
    provenance: Option<VectorProvenance>,
}

impl ValueRowIntervention {
    fn address(
        layer: usize,
        kv_head: usize,
        positions: impl IntoIterator<Item = usize>,
    ) -> Result<BTreeSet<usize>, VindexError> {
        let positions: BTreeSet<usize> = positions.into_iter().collect();
        if positions.is_empty() {
            return Err(VindexError::Parse(format!(
                "value-row intervention at layer {layer} kv head {kv_head} names no position"
            )));
        }
        Ok(positions)
    }

    /// The row slice becomes zero at each declared source position.
    pub fn zero(
        layer: usize,
        kv_head: usize,
        positions: impl IntoIterator<Item = usize>,
    ) -> Result<Self, VindexError> {
        Ok(Self {
            positions: Self::address(layer, kv_head, positions)?,
            layer,
            kv_head,
            kind: ValueRowKind::Zero,
            vector: None,
            provenance: None,
        })
    }

    /// The row slice becomes `vector` at each declared source position.
    /// `vector` must be non-empty and finite, and its hash must match
    /// `provenance`'s; its width is checked against the layer at admission.
    pub fn replace(
        layer: usize,
        kv_head: usize,
        positions: impl IntoIterator<Item = usize>,
        vector: Vec<f32>,
        provenance: VectorProvenance,
    ) -> Result<Self, VindexError> {
        let positions = Self::address(layer, kv_head, positions)?;
        if vector.is_empty() {
            return Err(VindexError::Parse(format!(
                "value-row `replace` at layer {layer} kv head {kv_head} carries an empty vector"
            )));
        }
        if let Some(i) = vector.iter().position(|v| !v.is_finite()) {
            return Err(VindexError::Parse(format!(
                "value-row `replace` at layer {layer} kv head {kv_head} carries a non-finite \
                 value at index {i}"
            )));
        }
        let actual = vector_sha256(&vector);
        if actual != provenance.sha256() {
            return Err(VindexError::Parse(format!(
                "value-row `replace` at layer {layer} kv head {kv_head}: the vector's bytes hash \
                 to {actual} but its provenance claims {} — the bytes handed over are not the \
                 bytes declared",
                provenance.sha256()
            )));
        }
        Ok(Self {
            layer,
            kv_head,
            positions,
            kind: ValueRowKind::Replace,
            vector: Some(vector),
            provenance: Some(provenance),
        })
    }

    pub fn layer(&self) -> usize {
        self.layer
    }

    pub fn kv_head(&self) -> usize {
        self.kv_head
    }

    pub fn kind(&self) -> ValueRowKind {
        self.kind
    }

    pub fn provenance(&self) -> Option<&VectorProvenance> {
        self.provenance.as_ref()
    }

    pub fn positions(&self) -> impl Iterator<Item = usize> + '_ {
        self.positions.iter().copied()
    }

    fn overlaps(&self, other: &Self) -> bool {
        self.layer == other.layer
            && self.kv_head == other.kv_head
            && self.positions.iter().any(|p| other.positions.contains(p))
    }

    /// The arithmetic, in place, on the full KV-width V row. Admission
    /// established that `(kv_head + 1) * head_dim <= row.len()` and that a
    /// `Replace` vector is `head_dim` wide.
    fn apply(&self, row: &mut [f32], head_dim: usize) {
        let slice = &mut row[self.kv_head * head_dim..(self.kv_head + 1) * head_dim];
        match &self.vector {
            None => slice.fill(0.0),
            Some(vector) => slice.copy_from_slice(vector),
        }
    }

    fn hash_into(&self, hasher: &mut Sha256) {
        hasher.update((self.layer as u64).to_le_bytes());
        hasher.update((self.kv_head as u64).to_le_bytes());
        hasher.update((self.positions.len() as u64).to_le_bytes());
        for p in &self.positions {
            hasher.update((*p as u64).to_le_bytes());
        }
        hasher.update(self.kind.name().as_bytes());
        hasher.update(
            self.provenance
                .as_ref()
                .map(VectorProvenance::sha256)
                .unwrap_or(""),
        );
    }
}

/// One value-row firing, as the step reports it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ValueRowFiring {
    pub layer: usize,
    pub kv_head: usize,
    pub position: usize,
    pub kind: ValueRowKind,
}

/// Every value-row intervention a run declares (V7). Carried inside
/// [`super::intervene_heads::HeadInterventionPlan`], so declaring none
/// threads nothing new through the session.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ValueRowPlan {
    rows: Vec<ValueRowIntervention>,
}

/// Separates the value-row declarations from the `ctx_h` ones inside one
/// declaration hash, so the two families can never hash alike.
const VALUE_ROW_HASH_DOMAIN: &[u8] = b"V3-INTERVENE-3 value rows";

impl ValueRowPlan {
    pub const fn none() -> Self {
        Self { rows: Vec::new() }
    }

    pub fn is_none(&self) -> bool {
        self.rows.is_empty()
    }

    pub fn declared(&self) -> usize {
        self.rows.len()
    }

    pub fn rows(&self) -> &[ValueRowIntervention] {
        &self.rows
    }

    /// Declare one more. Two sharing `(layer, kv_head, position)` refuse:
    /// which applied would depend on declaration order.
    pub fn with(mut self, row: ValueRowIntervention) -> Result<Self, VindexError> {
        if self.rows.iter().any(|r| r.overlaps(&row)) {
            return Err(VindexError::Parse(format!(
                "two value-row interventions share layer {} kv head {} at a position, and which \
                 applied would depend on declaration order",
                row.layer, row.kv_head
            )));
        }
        self.rows.push(row);
        Ok(self)
    }

    /// Refuse before the first token executes (V7). The carrier-topology
    /// refusals are the caller's ([`super::intervene_heads::HeadInterventionPlan::admit`]).
    pub fn admit(&self, plan: &ComponentOpPlan, ops: &PreparedOperands) -> Result<(), VindexError> {
        let first = ops.first_layer();
        let executed = first..first + ops.layers().len();
        for row in &self.rows {
            if !executed.contains(&row.layer) {
                return Err(VindexError::Parse(format!(
                    "value-row `{}` addresses layer {} but this image executes layers {}..{}",
                    row.kind.name(),
                    row.layer,
                    executed.start,
                    executed.end
                )));
            }
            let Some(op) = plan.layers[row.layer].attention.softmax() else {
                return Err(VindexError::Parse(format!(
                    "value-row `{}` addresses layer {}, which has no softmax attention heads",
                    row.kind.name(),
                    row.layer
                )));
            };
            if row.kv_head >= op.num_kv_heads {
                return Err(VindexError::Parse(format!(
                    "value-row `{}` addresses kv head {} but layer {} has {} kv heads",
                    row.kind.name(),
                    row.kv_head,
                    row.layer,
                    op.num_kv_heads
                )));
            }
            if let Some(width) = row.vector.as_ref().map(Vec::len) {
                if width != op.head_dim {
                    return Err(VindexError::Parse(format!(
                        "value-row `replace` at layer {} kv head {} carries a vector of width \
                         {width} on a head of width {}",
                        row.layer, row.kv_head, op.head_dim
                    )));
                }
            }
        }
        Ok(())
    }

    /// Apply every declaration at `(layer, position)` to the step's V
    /// row, in place; returns what fired. Called by the session between
    /// the step and the cache append (V1, V3).
    pub(super) fn apply_at(
        &self,
        layer: usize,
        position: usize,
        head_dim: usize,
        row: &mut [f32],
    ) -> Vec<ValueRowFiring> {
        self.rows
            .iter()
            .filter(|r| r.layer == layer && r.positions.contains(&position))
            .map(|r| {
                r.apply(row, head_dim);
                ValueRowFiring {
                    layer,
                    kv_head: r.kv_head,
                    position,
                    kind: r.kind,
                }
            })
            .collect()
    }

    pub(super) fn hash_into(&self, hasher: &mut Sha256) {
        if self.is_none() {
            return;
        }
        hasher.update(VALUE_ROW_HASH_DOMAIN);
        for row in &self.rows {
            row.hash_into(hasher);
        }
    }

    /// Declared `(layer, kv_head, position)` addresses a run of
    /// `positions_executed` positions never reached.
    pub fn unreached(&self, positions_executed: usize) -> Vec<(usize, usize, usize)> {
        self.rows
            .iter()
            .flat_map(|r| {
                r.positions
                    .iter()
                    .filter(move |&&p| p >= positions_executed)
                    .map(move |&p| (r.layer, r.kv_head, p))
            })
            .collect()
    }
}

/// The observer that sources a V row slice from another run (V6): copies
/// the UNINTERVENED `kv_head` row at declared `(layer, kv_head, position)`
/// addresses into memory. Fed from the head record at that position,
/// whose last source row is the position's own `v`, and which fires
/// inside the step, before the session applies any value-row change.
#[derive(Debug, Default)]
pub struct ValueRowCapture {
    wanted: BTreeSet<(usize, usize, usize)>,
    captured: BTreeMap<(usize, usize, usize), Vec<f32>>,
}

impl ValueRowCapture {
    pub fn at(addresses: impl IntoIterator<Item = (usize, usize, usize)>) -> Self {
        Self {
            wanted: addresses.into_iter().collect(),
            captured: BTreeMap::new(),
        }
    }

    pub fn get(&self, layer: usize, kv_head: usize, position: usize) -> Option<&[f32]> {
        self.captured
            .get(&(layer, kv_head, position))
            .map(Vec::as_slice)
    }

    pub fn captured(&self) -> usize {
        self.captured.len()
    }

    /// Observe one head record. Several query heads may share a KV head;
    /// they carry the same row, so the first is kept.
    pub fn observe(&mut self, layer: usize, record: &super::observe::AttentionHeadRecord<'_>) {
        let key = (layer, record.kv_head, record.position);
        if !self.wanted.contains(&key) || self.captured.contains_key(&key) {
            return;
        }
        if let Some(own) = record.source_values.last() {
            self.captured.insert(key, own.to_vec());
        }
    }

    /// A `Replace` whose vector is the row captured from `run_id` at
    /// `from`, applied at `(layer, kv_head, positions)`.
    pub fn intervention(
        &self,
        run_id: &str,
        from: (usize, usize, usize),
        layer: usize,
        kv_head: usize,
        positions: impl IntoIterator<Item = usize>,
    ) -> Result<ValueRowIntervention, VindexError> {
        let (from_layer, from_kv_head, from_position) = from;
        let vector = self
            .get(from_layer, from_kv_head, from_position)
            .ok_or_else(|| {
                VindexError::Parse(format!(
                    "no value row was captured from run `{run_id}` at layer {from_layer} kv head \
                     {from_kv_head} position {from_position}"
                ))
            })?
            .to_vec();
        let provenance = VectorProvenance::CapturedValue {
            run_id: run_id.to_string(),
            layer: from_layer,
            kv_head: from_kv_head,
            position: from_position,
            sha256: vector_sha256(&vector),
        };
        ValueRowIntervention::replace(layer, kv_head, positions, vector, provenance)
    }
}
