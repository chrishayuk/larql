//! Which graph schema a container is written at, and what it asks of a reader.
//!
//! Most containers are [`GRAPH_SCHEMA`]. One whose graph says something an
//! older reader would silently ignore is written at
//! [`GRAPH_SCHEMA_FEATURES`] and lists each such relationship by name, so a
//! reader that does not know it refuses instead of computing another
//! function (GEMMA4-E4B-1, D1). Every reader of a system graph goes through
//! [`parse_system_graph`].

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::VindexError;

use super::{SystemGraph, GRAPH_SCHEMA};

/// The schema of a graph that uses at least one [`GraphFeature`].
pub const GRAPH_SCHEMA_FEATURES: u32 = 7;

/// A relationship a reader must know to compute the right function.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GraphFeature {
    /// A layer's attention reads keys and values another layer produced.
    KvSource,
    /// Every layer reads its slice of a per-token stream computed ahead of
    /// the stack.
    LayerInputStream,
}

impl SystemGraph {
    /// The features this graph's contents use, in order, each once.
    pub fn used_features(&self) -> Vec<GraphFeature> {
        let reads_kv = self
            .components
            .iter()
            .filter_map(|c| c.attention.as_ref())
            .flatten()
            .any(|layer| layer.kv_producer().is_some());
        let has_stream = self
            .components
            .iter()
            .any(|c| c.layer_input_stream.is_some());
        [
            reads_kv.then_some(GraphFeature::KvSource),
            has_stream.then_some(GraphFeature::LayerInputStream),
        ]
        .into_iter()
        .flatten()
        .collect()
    }

    /// State the schema and features this graph's contents require. The
    /// builder's last act.
    pub(crate) fn seal_features(&mut self) {
        self.required_features = self.used_features();
        self.schema = if self.required_features.is_empty() {
            GRAPH_SCHEMA
        } else {
            GRAPH_SCHEMA_FEATURES
        };
    }
}

/// Read a graph document, refusing one this build cannot honour in full.
pub fn parse_system_graph(text: &str, name: &str) -> Result<SystemGraph, VindexError> {
    check_graph_schema(text, name)?;
    let graph: SystemGraph =
        serde_json::from_str(text).map_err(|e| VindexError::Parse(format!("parse {name}: {e}")))?;
    let used = graph.used_features();
    if used != graph.required_features {
        return Err(VindexError::Parse(format!(
            "{name} is schema v{} and requires {:?}, but its contents use {used:?}; a graph \
             must name exactly the features it uses, so this one was altered or badly written",
            graph.schema, graph.required_features
        )));
    }
    Ok(graph)
}

/// Refuse a graph this build cannot read, naming the versions and the
/// remedy.
///
/// Deliberately separate from deserialising the graph: the schema must be
/// legible even when the rest of the document is not, which is the whole
/// situation a version field exists for.
pub(crate) fn check_graph_schema(text: &str, name: &str) -> Result<(), VindexError> {
    let probe: Value =
        serde_json::from_str(text).map_err(|e| VindexError::Parse(format!("parse {name}: {e}")))?;
    let found = probe
        .get("schema")
        .and_then(Value::as_u64)
        .ok_or_else(|| VindexError::Parse(format!("{name} records no schema version")))?;
    if found == u64::from(GRAPH_SCHEMA) {
        return Ok(());
    }
    if found == u64::from(GRAPH_SCHEMA_FEATURES) {
        return check_required_features(&probe, name);
    }
    Err(VindexError::Parse(format!(
        "{name} is schema v{found}, this build reads v{GRAPH_SCHEMA} and \
         v{GRAPH_SCHEMA_FEATURES} — re-encode the \
         container. Older graphs cannot be upgraded in place: each schema step added a judged \
         semantic fact whose absence is indistinguishable from a deliberate \"this model has \
         no such operation\", and inventing either answer is the guess the version exists to \
         prevent."
    )))
}

fn check_required_features(probe: &Value, name: &str) -> Result<(), VindexError> {
    let listed = probe
        .get("required_features")
        .and_then(Value::as_array)
        .filter(|list| !list.is_empty())
        .ok_or_else(|| {
            VindexError::Parse(format!(
                "{name} is schema v{GRAPH_SCHEMA_FEATURES} and lists no required features, \
                 which is the one thing that schema exists to state"
            ))
        })?;
    for feature in listed {
        if serde_json::from_value::<GraphFeature>(feature.clone()).is_err() {
            return Err(VindexError::Parse(format!(
                "{name} requires the feature {feature}, which this build does not know; a newer \
                 LARQL can read it"
            )));
        }
    }
    Ok(())
}
