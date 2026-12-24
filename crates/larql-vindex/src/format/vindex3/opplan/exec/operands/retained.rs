//! Refusing to read what the graph keeps only for provenance.

use std::collections::{BTreeMap, BTreeSet};

use super::{OperandRef, OperandStore};
use crate::error::VindexError;
use crate::format::vindex3::graph::SystemGraph;

pub(super) fn by_object(graph: &SystemGraph) -> BTreeMap<String, BTreeSet<String>> {
    graph
        .objects
        .iter()
        .filter(|object| !object.retained.is_empty())
        .map(|object| {
            let names = object.retained.iter().map(|kept| kept.tensor.clone());
            (object.id.clone(), names.collect())
        })
        .collect()
}

impl OperandStore {
    pub(super) fn refuse_retained(&self, operand: &OperandRef) -> Result<(), VindexError> {
        let kept = self
            .retained
            .get(&operand.object)
            .is_some_and(|names| names.contains(&operand.tensor));
        if kept {
            return Err(VindexError::Parse(format!(
                "`{}` in `{}` is kept so the source can be recovered, and the model never \
                 reads it; no operation may bind it",
                operand.tensor, operand.object
            )));
        }
        Ok(())
    }
}
