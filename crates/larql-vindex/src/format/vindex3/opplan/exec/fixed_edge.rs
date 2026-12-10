//! GRAPH-EDGE-1: a softmax head executed as a fixed positional edge.
//!
//! A [`FixedEdge`] declares that one query head at one layer does not
//! attend: at every position `p` its mixed value is a fixed weighted
//! sum of cached value rows at declared sources — an offset back from
//! `p` (`Offset(1)` is the previous token) or an absolute position
//! (`Position(0)` is the first token). The head's own V rows and the
//! layer's `o_proj` are the model's, unchanged; what the edge removes is
//! the head's addressing: its query projection, its key projection when
//! every query head reading that KV head is edged, and the scoring and
//! softmax over the cached keys.
//!
//! **This is a different computation, declared as one.** It reproduces
//! the dense head only as well as the head's own attention matched the
//! edge; GRAPH-PREV-001 measured that before this was built. Nothing
//! here claims equality with dense execution — the parity a caller may
//! quote is the one it measured.
//!
//! **Boundary rule.** At position `p`, a source outside `[start, p]`
//! (`start` the plan's retention authority) is dropped and the remaining
//! weights renormalised; when none remains, the head reads its own row,
//! `p` — which is what a softmax over the single visible position yields.
//!
//! What it refuses, before the first token: a layer off the executed
//! range or without softmax heads, a head outside the layer, two edges on
//! one head, an empty source list, a non-finite or non-positive weight,
//! weights that do not sum to one, attention sinks (an edge has no sink
//! mass to keep), a query projection fused with a gate (the skipped
//! rows would not be contiguous per head), and values derived from keys
//! (the key rows could not be skipped).

use sha2::{Digest, Sha256};

use super::super::ComponentOpPlan;
use super::prepared::PreparedOperands;
use crate::error::VindexError;

/// How far a declared weight sum may sit from one.
const WEIGHT_SUM_TOLERANCE: f32 = 1e-4;

/// Where an edge reads a value row from, at query position `p`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EdgeSource {
    /// `p - k`: `Offset(0)` is the position itself, `Offset(1)` the one before.
    Offset(usize),
    /// An absolute position: `Position(0)` is the first token.
    Position(usize),
}

impl EdgeSource {
    fn at(self, position: usize) -> Option<usize> {
        match self {
            Self::Offset(k) => position.checked_sub(k),
            Self::Position(q) => (q <= position).then_some(q),
        }
    }

    fn hash_into(self, hasher: &mut Sha256) {
        match self {
            Self::Offset(k) => {
                hasher.update(b"o");
                hasher.update((k as u64).to_le_bytes());
            }
            Self::Position(q) => {
                hasher.update(b"p");
                hasher.update((q as u64).to_le_bytes());
            }
        }
    }
}

/// One head executed as a fixed weighted neighbourhood.
#[derive(Debug, Clone, PartialEq)]
pub struct FixedEdge {
    pub layer: usize,
    pub head: usize,
    sources: Vec<(EdgeSource, f32)>,
}

impl FixedEdge {
    /// Refuses an empty list, a repeated source, a weight that is not
    /// finite and positive, and weights that do not sum to one.
    pub fn new(
        layer: usize,
        head: usize,
        sources: Vec<(EdgeSource, f32)>,
    ) -> Result<Self, VindexError> {
        let at = || format!("the edge at layer {layer} head {head}");
        if sources.is_empty() {
            return Err(VindexError::Parse(format!("{} names no source", at())));
        }
        for (i, (source, weight)) in sources.iter().enumerate() {
            if !(weight.is_finite() && *weight > 0.0) {
                return Err(VindexError::Parse(format!(
                    "{} weights {source:?} by {weight}; a weight must be finite and positive",
                    at()
                )));
            }
            if sources[..i].iter().any(|(s, _)| s == source) {
                return Err(VindexError::Parse(format!(
                    "{} names {source:?} twice",
                    at()
                )));
            }
        }
        let sum: f32 = sources.iter().map(|(_, w)| w).sum();
        if (sum - 1.0).abs() > WEIGHT_SUM_TOLERANCE {
            return Err(VindexError::Parse(format!(
                "{}'s weights sum to {sum}, not 1",
                at()
            )));
        }
        Ok(Self {
            layer,
            head,
            sources,
        })
    }

    /// The single edge to the previous position.
    pub fn previous(layer: usize, head: usize) -> Self {
        Self {
            layer,
            head,
            sources: vec![(EdgeSource::Offset(1), 1.0)],
        }
    }

    pub fn sources(&self) -> &[(EdgeSource, f32)] {
        &self.sources
    }

    /// The positions and weights this edge reads at `position`, under the
    /// boundary rule in the module documentation.
    pub fn resolve(&self, position: usize, start: usize) -> Vec<(usize, f32)> {
        let mut picked: Vec<(usize, f32)> = self
            .sources
            .iter()
            .filter_map(|&(source, weight)| {
                source
                    .at(position)
                    .filter(|&p| p >= start)
                    .map(|p| (p, weight))
            })
            .collect();
        let total: f32 = picked.iter().map(|(_, w)| w).sum();
        if picked.is_empty() || total <= 0.0 {
            return vec![(position, 1.0)];
        }
        for (_, w) in picked.iter_mut() {
            *w /= total;
        }
        picked
    }

    fn hash_into(&self, hasher: &mut Sha256) {
        hasher.update(b"edge");
        hasher.update((self.layer as u64).to_le_bytes());
        hasher.update((self.head as u64).to_le_bytes());
        for (source, weight) in &self.sources {
            source.hash_into(hasher);
            hasher.update(weight.to_le_bytes());
        }
    }
}

/// Every declared edge of one run.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct FixedEdgePlan {
    edges: Vec<FixedEdge>,
}

impl FixedEdgePlan {
    pub const fn none() -> Self {
        Self { edges: Vec::new() }
    }

    pub fn is_none(&self) -> bool {
        self.edges.is_empty()
    }

    /// Declare one more; a second edge on one head is refused.
    pub fn with(mut self, edge: FixedEdge) -> Result<Self, VindexError> {
        if self
            .edges
            .iter()
            .any(|e| e.layer == edge.layer && e.head == edge.head)
        {
            return Err(VindexError::Parse(format!(
                "two edges are declared on layer {} head {}",
                edge.layer, edge.head
            )));
        }
        self.edges.push(edge);
        Ok(self)
    }

    pub fn edges(&self) -> &[FixedEdge] {
        &self.edges
    }

    pub(super) fn at_layer(&self, layer: usize) -> Vec<&FixedEdge> {
        self.edges.iter().filter(|e| e.layer == layer).collect()
    }

    /// The refusals in the module documentation that need the plan.
    pub fn admit(&self, plan: &ComponentOpPlan, ops: &PreparedOperands) -> Result<(), VindexError> {
        let first = ops.first_layer();
        let executed = first..first + ops.layers().len();
        for edge in &self.edges {
            let at = format!("the edge at layer {} head {}", edge.layer, edge.head);
            if !executed.contains(&edge.layer) {
                return Err(VindexError::Parse(format!(
                    "{at} addresses a layer this image does not execute ({}..{})",
                    executed.start, executed.end
                )));
            }
            let Some(op) = plan.layers[edge.layer].attention.softmax() else {
                return Err(VindexError::Parse(format!(
                    "{at} addresses a layer without softmax attention heads"
                )));
            };
            if edge.head >= op.num_q_heads {
                return Err(VindexError::Parse(format!(
                    "{at} names a head the layer does not have ({} query heads)",
                    op.num_q_heads
                )));
            }
            if op.sinks.is_some() {
                return Err(VindexError::Parse(format!(
                    "{at} is on a layer with attention sinks; an edge keeps no sink mass"
                )));
            }
            if op.output_gate.as_ref().is_some_and(|g| {
                matches!(
                    g.spec.source,
                    larql_models::config::GateSource::FusedQueryProjection
                )
            }) {
                return Err(VindexError::Parse(format!(
                    "{at} is on a layer whose gate is fused into the query projection, where a \
                     head's query rows are not contiguous"
                )));
            }
            if op.v_from_k {
                return Err(VindexError::Parse(format!(
                    "{at} is on a layer whose values are derived from its keys, so its key rows \
                     cannot be skipped"
                )));
            }
        }
        Ok(())
    }

    /// Adds nothing when no edge is declared, so a plan without edges
    /// hashes exactly as it did before edges existed.
    pub(super) fn hash_into(&self, hasher: &mut Sha256) {
        for edge in &self.edges {
            edge.hash_into(hasher);
        }
    }
}

/// One edged head at one position, and what its execution did not do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EdgeFiring {
    pub layer: usize,
    pub head: usize,
    pub position: usize,
    /// Value rows the edge read (its resolved sources).
    pub sources_read: usize,
    /// Cached keys the head did not score.
    pub keys_not_scored: usize,
    /// Query-projection rows not computed (the head's `head_dim`).
    pub q_rows_skipped: usize,
    /// Key-projection rows not computed: the KV head's `head_dim` when
    /// every query head reading it is edged, else 0.
    pub k_rows_skipped: usize,
}
