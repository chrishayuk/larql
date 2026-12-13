//! V3-INTERVENE-3/4: what ONE source position leaves in the KV cache for
//! ONE KV head, its V row (what it supplies) or its K row (how it is
//! found), changed where the model stores it.
//!
//! A cache-row intervention is a declared object: an address `(layer,
//! kv_head, positions, row)`, a kind (`Zero`, `Replace(v)`) and, for
//! `Replace`, a vector provenance with a checked hash (V3-INTERVENE-1's
//! vocabulary). At each declared source position it changes the
//! `kv_head` slice of the row that position's own step produced, after
//! the step and before the row enters the cache. The source position's
//! own read has already happened; every later position reads the changed
//! row.
//! - A V-row change leaves every query, key and weight at the layer as
//!   computed: it changes what a head READS.
//! - A K-row change leaves every V row at the layer as computed: it
//!   changes where a head FINDS.
//!
//! Contracts: `docs/v3-intervene-3-source-value.md` (`row: value`) and
//! `docs/v3-intervene-4-source-key.md` (`row: key`).

use std::collections::{BTreeMap, BTreeSet};

use sha2::{Digest, Sha256};

use super::super::ComponentOpPlan;
use super::intervene::{vector_sha256, VectorProvenance};
use super::prepared::PreparedOperands;
use crate::error::VindexError;

/// Which cached row an intervention changes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CacheRow {
    /// The K row, exactly as cached: after any k-norm and rotary encoding.
    Key,
    /// The V row.
    Value,
}

impl CacheRow {
    pub fn name(self) -> &'static str {
        match self {
            Self::Key => "key",
            Self::Value => "value",
        }
    }
}

/// What a cache-row intervention does to the cached row slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum CacheRowKind {
    /// The slice becomes zero.
    Zero,
    /// The slice becomes a declared `head_dim`-wide vector.
    Replace,
}

impl CacheRowKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Zero => "zero",
            Self::Replace => "replace",
        }
    }
}

/// One declared change to one KV head's cached row, at declared source positions.
#[derive(Debug, Clone, PartialEq)]
pub struct CacheRowIntervention {
    row: CacheRow,
    layer: usize,
    kv_head: usize,
    positions: BTreeSet<usize>,
    kind: CacheRowKind,
    vector: Option<Vec<f32>>,
    provenance: Option<VectorProvenance>,
}

impl CacheRowIntervention {
    fn address(
        row: CacheRow,
        layer: usize,
        kv_head: usize,
        positions: impl IntoIterator<Item = usize>,
    ) -> Result<BTreeSet<usize>, VindexError> {
        let positions: BTreeSet<usize> = positions.into_iter().collect();
        if positions.is_empty() {
            return Err(VindexError::Parse(format!(
                "{} cache-row intervention at layer {layer} kv head {kv_head} names no position",
                row.name()
            )));
        }
        Ok(positions)
    }

    /// The row slice becomes zero at each declared source position.
    pub fn zero(
        row: CacheRow,
        layer: usize,
        kv_head: usize,
        positions: impl IntoIterator<Item = usize>,
    ) -> Result<Self, VindexError> {
        Ok(Self {
            positions: Self::address(row, layer, kv_head, positions)?,
            row,
            layer,
            kv_head,
            kind: CacheRowKind::Zero,
            vector: None,
            provenance: None,
        })
    }

    /// The row slice becomes `vector` at each declared source position.
    /// `vector` must be non-empty and finite, and its hash must match
    /// `provenance`'s. A captured vector must be of the same row, and a
    /// captured KEY may be placed only at the position it was captured at
    /// (V3-INTERVENE-4, K3). Width is checked against the layer at admission.
    pub fn replace(
        row: CacheRow,
        layer: usize,
        kv_head: usize,
        positions: impl IntoIterator<Item = usize>,
        vector: Vec<f32>,
        provenance: VectorProvenance,
    ) -> Result<Self, VindexError> {
        let positions = Self::address(row, layer, kv_head, positions)?;
        let at = format!(
            "{} `replace` at layer {layer} kv head {kv_head}",
            row.name()
        );
        if vector.is_empty() {
            return Err(VindexError::Parse(format!("{at} carries an empty vector")));
        }
        if let Some(i) = vector.iter().position(|v| !v.is_finite()) {
            return Err(VindexError::Parse(format!(
                "{at} carries a non-finite value at index {i}"
            )));
        }
        let actual = vector_sha256(&vector);
        if actual != provenance.sha256() {
            return Err(VindexError::Parse(format!(
                "{at}: the vector's bytes hash to {actual} but its provenance claims {} — the \
                 bytes handed over are not the bytes declared",
                provenance.sha256()
            )));
        }
        if let VectorProvenance::CapturedCacheRow {
            row: captured,
            position: from,
            ..
        } = &provenance
        {
            if *captured != row {
                return Err(VindexError::Parse(format!(
                    "{at} is given a captured {} row; a cache-row replacement takes a row of its \
                     own kind",
                    captured.name()
                )));
            }
            if row == CacheRow::Key && positions.iter().any(|p| p != from) {
                return Err(VindexError::Parse(format!(
                    "{at}: a key captured at position {from} may be placed only at position \
                     {from} — a cached key carries its position's encoding"
                )));
            }
        }
        Ok(Self {
            row,
            layer,
            kv_head,
            positions,
            kind: CacheRowKind::Replace,
            vector: Some(vector),
            provenance: Some(provenance),
        })
    }

    pub fn row(&self) -> CacheRow {
        self.row
    }

    pub fn layer(&self) -> usize {
        self.layer
    }

    pub fn kv_head(&self) -> usize {
        self.kv_head
    }

    pub fn kind(&self) -> CacheRowKind {
        self.kind
    }

    pub fn provenance(&self) -> Option<&VectorProvenance> {
        self.provenance.as_ref()
    }

    pub fn positions(&self) -> impl Iterator<Item = usize> + '_ {
        self.positions.iter().copied()
    }

    fn overlaps(&self, other: &Self) -> bool {
        self.row == other.row
            && self.layer == other.layer
            && self.kv_head == other.kv_head
            && self.positions.iter().any(|p| other.positions.contains(p))
    }

    /// The arithmetic, in place, on the full KV-width row. Admission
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
        hasher.update(self.row.name().as_bytes());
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

/// One cache-row firing, as the step reports it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheRowFiring {
    pub row: CacheRow,
    pub layer: usize,
    pub kv_head: usize,
    pub position: usize,
    pub kind: CacheRowKind,
}

/// An address declared and never reached: `(row, layer, kv_head, position)`.
pub type CacheRowUnreached = (CacheRow, usize, usize, usize);

/// Every cache-row intervention a run declares. Carried inside
/// [`super::intervene_heads::HeadInterventionPlan`], so declaring none
/// threads nothing new through the session.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CacheRowPlan {
    rows: Vec<CacheRowIntervention>,
}

/// Separates the cache-row declarations from the `ctx_h` ones inside one
/// declaration hash, so the two families can never hash alike.
const CACHE_ROW_HASH_DOMAIN: &[u8] = b"V3-INTERVENE-3/4 cache rows";

impl CacheRowPlan {
    pub const fn none() -> Self {
        Self { rows: Vec::new() }
    }

    pub fn is_none(&self) -> bool {
        self.rows.is_empty()
    }

    pub fn declared(&self) -> usize {
        self.rows.len()
    }

    pub fn rows(&self) -> &[CacheRowIntervention] {
        &self.rows
    }

    /// Declare one more. Two sharing `(row, layer, kv_head, position)`
    /// refuse: which applied would depend on declaration order.
    pub fn with(mut self, row: CacheRowIntervention) -> Result<Self, VindexError> {
        if self.rows.iter().any(|r| r.overlaps(&row)) {
            return Err(VindexError::Parse(format!(
                "two {} cache-row interventions share layer {} kv head {} at a position, and \
                 which applied would depend on declaration order",
                row.row.name(),
                row.layer,
                row.kv_head
            )));
        }
        self.rows.push(row);
        Ok(self)
    }

    /// Refuse before the first token executes. The carrier-topology
    /// refusals are the caller's ([`super::intervene_heads::HeadInterventionPlan::admit`]).
    pub fn admit(&self, plan: &ComponentOpPlan, ops: &PreparedOperands) -> Result<(), VindexError> {
        let first = ops.first_layer();
        let executed = first..first + ops.layers().len();
        for r in &self.rows {
            let what = format!("{} `{}`", r.row.name(), r.kind.name());
            if !executed.contains(&r.layer) {
                return Err(VindexError::Parse(format!(
                    "{what} addresses layer {} but this image executes layers {}..{}",
                    r.layer, executed.start, executed.end
                )));
            }
            let Some(op) = plan.layers[r.layer].attention.softmax() else {
                return Err(VindexError::Parse(format!(
                    "{what} addresses layer {}, which has no softmax attention heads",
                    r.layer
                )));
            };
            if r.kv_head >= op.num_kv_heads {
                return Err(VindexError::Parse(format!(
                    "{what} addresses kv head {} but layer {} has {} kv heads",
                    r.kv_head, r.layer, op.num_kv_heads
                )));
            }
            if let Some(width) = r.vector.as_ref().map(Vec::len) {
                if width != op.head_dim {
                    return Err(VindexError::Parse(format!(
                        "{what} at layer {} kv head {} carries a vector of width {width} on a \
                         head of width {}",
                        r.layer, r.kv_head, op.head_dim
                    )));
                }
            }
        }
        Ok(())
    }

    /// Apply every declaration at `(layer, position)` to the step's K and V
    /// rows, in place; returns what fired. Called by the session between
    /// the step and the cache append.
    pub(super) fn apply_at(
        &self,
        layer: usize,
        position: usize,
        head_dim: usize,
        key: &mut [f32],
        value: &mut [f32],
    ) -> Vec<CacheRowFiring> {
        self.rows
            .iter()
            .filter(|r| r.layer == layer && r.positions.contains(&position))
            .map(|r| {
                r.apply(
                    match r.row {
                        CacheRow::Key => &mut *key,
                        CacheRow::Value => &mut *value,
                    },
                    head_dim,
                );
                CacheRowFiring {
                    row: r.row,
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
        hasher.update(CACHE_ROW_HASH_DOMAIN);
        for row in &self.rows {
            row.hash_into(hasher);
        }
    }

    /// Declared addresses a run of `positions_executed` positions never reached.
    pub fn unreached(&self, positions_executed: usize) -> Vec<CacheRowUnreached> {
        self.rows
            .iter()
            .flat_map(|r| {
                r.positions
                    .iter()
                    .filter(move |&&p| p >= positions_executed)
                    .map(move |&p| (r.row, r.layer, r.kv_head, p))
            })
            .collect()
    }
}

/// A capture address: `(row, layer, kv_head, position)`.
pub type CacheRowAddress = (CacheRow, usize, usize, usize);

/// The observer that sources a cached row slice from another run: copies
/// the UNINTERVENED `kv_head` row at declared addresses into memory. Fed
/// from the head record at that position, whose last source row and last
/// source key are the position's own cached V and K, and which fires
/// inside the step, before the session applies any cache-row change.
#[derive(Debug, Default)]
pub struct CacheRowCapture {
    wanted: BTreeSet<CacheRowAddress>,
    captured: BTreeMap<CacheRowAddress, Vec<f32>>,
}

impl CacheRowCapture {
    pub fn at(addresses: impl IntoIterator<Item = CacheRowAddress>) -> Self {
        Self {
            wanted: addresses.into_iter().collect(),
            captured: BTreeMap::new(),
        }
    }

    pub fn get(&self, address: CacheRowAddress) -> Option<&[f32]> {
        self.captured.get(&address).map(Vec::as_slice)
    }

    pub fn captured(&self) -> usize {
        self.captured.len()
    }

    /// Observe one head record. Several query heads may share a KV head;
    /// they carry the same rows, so the first is kept.
    pub fn observe(&mut self, layer: usize, record: &super::observe::AttentionHeadRecord<'_>) {
        for (row, own) in [
            (CacheRow::Value, record.source_values.last()),
            (CacheRow::Key, record.source_keys.last()),
        ] {
            let key = (row, layer, record.kv_head, record.position);
            if !self.wanted.contains(&key) || self.captured.contains_key(&key) {
                continue;
            }
            if let Some(own) = own {
                self.captured.insert(key, own.to_vec());
            }
        }
    }

    /// A `Replace` whose vector is the row captured from `run_id` at
    /// `from`, applied at `(layer, kv_head, positions)` for the same row.
    pub fn intervention(
        &self,
        run_id: &str,
        from: CacheRowAddress,
        layer: usize,
        kv_head: usize,
        positions: impl IntoIterator<Item = usize>,
    ) -> Result<CacheRowIntervention, VindexError> {
        let (row, from_layer, from_kv_head, from_position) = from;
        let vector = self
            .get(from)
            .ok_or_else(|| {
                VindexError::Parse(format!(
                    "no {} row was captured from run `{run_id}` at layer {from_layer} kv head \
                     {from_kv_head} position {from_position}",
                    row.name()
                ))
            })?
            .to_vec();
        let provenance = VectorProvenance::CapturedCacheRow {
            row,
            run_id: run_id.to_string(),
            layer: from_layer,
            kv_head: from_kv_head,
            position: from_position,
            sha256: vector_sha256(&vector),
        };
        CacheRowIntervention::replace(row, layer, kv_head, positions, vector, provenance)
    }
}
