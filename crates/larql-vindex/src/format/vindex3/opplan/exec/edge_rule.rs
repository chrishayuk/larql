//! GRAPH-EQUIV-001: a conditional edge's rules.
//!
//! A rule tests the token that entered one position relative to the query
//! position — `p - offset` — against a set of token ids, and on a match
//! decides what the edged head does at `p`: read other sources, or run
//! dense. The ids are data the caller declares; nothing here knows what a
//! token means in any vocabulary.
//!
//! A rule never matches where `p - offset` is before the first position.
//! It is refused where that position was entered without a token (an
//! external embedding row), because "no token" is not "a token outside
//! the set".

use std::collections::BTreeSet;

use sha2::{Digest, Sha256};

use super::fixed_edge::{checked_sources, hash_sources, EdgeSource};
use crate::error::VindexError;

/// What a matching rule makes the head do.
#[derive(Debug, Clone, PartialEq)]
pub enum EdgeAction {
    /// Read these sources instead of the edge's default ones.
    Sources(Vec<(EdgeSource, f32)>),
    /// Run the head's dense attention at this position.
    Dense,
}

/// `WHEN TOKEN AT OFFSET <offset> IN (<ids>) THEN <action>`.
#[derive(Debug, Clone, PartialEq)]
pub struct EdgeRule {
    offset: usize,
    tokens: BTreeSet<u32>,
    then: EdgeAction,
}

impl EdgeRule {
    /// Refuses an empty token set and, for a sources action, what
    /// [`super::fixed_edge::FixedEdge::new`] refuses.
    pub fn new(
        offset: usize,
        tokens: impl IntoIterator<Item = u32>,
        then: EdgeAction,
    ) -> Result<Self, VindexError> {
        let tokens: BTreeSet<u32> = tokens.into_iter().collect();
        if tokens.is_empty() {
            return Err(VindexError::Parse(format!(
                "an edge rule at offset {offset} tests an empty token set"
            )));
        }
        let then = match then {
            EdgeAction::Sources(sources) => EdgeAction::Sources(checked_sources(
                &format!("the edge rule at offset {offset}"),
                sources,
            )?),
            EdgeAction::Dense => EdgeAction::Dense,
        };
        Ok(Self {
            offset,
            tokens,
            then,
        })
    }

    pub fn offset(&self) -> usize {
        self.offset
    }

    pub fn tokens(&self) -> &BTreeSet<u32> {
        &self.tokens
    }

    pub fn then(&self) -> &EdgeAction {
        &self.then
    }

    pub(super) fn matches(
        &self,
        position: usize,
        token_at: &dyn Fn(usize) -> Result<u32, VindexError>,
    ) -> Result<bool, VindexError> {
        match position.checked_sub(self.offset) {
            Some(q) => Ok(self.tokens.contains(&token_at(q)?)),
            None => Ok(false),
        }
    }

    pub(super) fn hash_into(&self, hasher: &mut Sha256) {
        hasher.update(b"rule");
        hasher.update((self.offset as u64).to_le_bytes());
        hasher.update((self.tokens.len() as u64).to_le_bytes());
        for t in &self.tokens {
            hasher.update(t.to_le_bytes());
        }
        match &self.then {
            EdgeAction::Dense => hasher.update(b"dense"),
            EdgeAction::Sources(sources) => {
                hasher.update(b"sources");
                hash_sources(sources, hasher);
            }
        }
    }
}
