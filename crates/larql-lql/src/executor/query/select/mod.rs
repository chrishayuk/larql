//! `SELECT * FROM {EDGES, FEATURES, ENTITIES}` and `NEAREST TO`.
//!
//! Each verb lives in its own file so the per-file budget stays
//! reviewable and so per-verb tests against the synthetic vindex
//! fixture stay scoped.
//!
//! Defaults and table widths shared across verbs live as `pub(super)`
//! constants in `format.rs`, with `// why` comments explaining how
//! each was chosen.

mod columns;
pub(crate) mod edges;
mod entities;
mod features;
mod format;
mod nearest;

use crate::ast::{Condition, Field, NearestClause, OrderBy, SelectSource};
use crate::error::LqlError;
use crate::executor::clause_refusal::refuse_clauses;
use crate::executor::Session;

pub(crate) use columns::{names_fields, OrderKey};
pub(super) use format::EDGES_WALK_TOP_K;

impl Session {
    pub(crate) fn exec_select_from(
        &self,
        source: &SelectSource,
        fields: &[Field],
        conditions: &[Condition],
        nearest: Option<&NearestClause>,
        order: Option<&OrderBy>,
        limit: Option<u32>,
    ) -> Result<Vec<String>, LqlError> {
        let edges_only = [
            ("NEAREST TO", nearest.is_some()),
            ("ORDER BY", order.is_some()),
        ];
        match source {
            SelectSource::Edges => self.exec_select(fields, conditions, nearest, order, limit),
            SelectSource::Features => {
                refuse_clauses("SELECT", "FROM FEATURES", &edges_only)?;
                self.exec_select_features(fields, conditions, limit)
            }
            SelectSource::Entities => {
                refuse_clauses("SELECT", "FROM ENTITIES", &edges_only)?;
                refuse_clauses(
                    "SELECT",
                    "FROM ENTITIES",
                    &[(
                        "a field list (its columns are fixed; use *)",
                        names_fields(fields),
                    )],
                )?;
                self.exec_select_entities(conditions, limit)
            }
        }
    }
}
