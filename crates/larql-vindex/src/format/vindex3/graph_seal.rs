//! The digest that ties `index.json` to the system graph beside it.
//!
//! The graph states what a container computes: an attention scale changed
//! there changes every answer while each segment still hashes to what the
//! index records. [`Vindex3Index::system_graph_sha256`] covers it.
//!
//! Every writer that writes an index seals the graph it ships, including a
//! copy of one that was never sealed: the digest says the file is the one this
//! container was written with, and nothing about the source it came from.
//! Two carry what their source says instead, and add nothing. `compact` copies
//! the index byte for byte. A container with a weight-patch ledger is judged
//! against the base it edits, by a verifier whose contract names every index
//! field that may differ, and this is not one of them.
//! Readers go through [`read_graph`], so none can run a graph that the index
//! does not describe.

use std::path::Path;

use super::index::Vindex3Index;
use super::represent::compile::hash_bytes;
use crate::error::VindexError;

impl Vindex3Index {
    /// Record `graph`, the bytes of the graph file as written.
    pub fn seal_graph(&mut self, graph: &[u8]) {
        self.system_graph_sha256 = Some(hash_bytes(graph));
    }

    /// [`Self::seal_graph`] for the graph already copied into `root`. A digest
    /// the source carried is checked against the copy, not replaced, and a
    /// container with a weight-patch ledger gains none.
    pub(crate) fn seal_graph_in(&mut self, root: &Path) -> Result<(), VindexError> {
        if let Some(name) = self.system_graph.clone() {
            let graph = read_graph(root, &name, self.system_graph_sha256.as_deref())?;
            if self.weight_patches.is_none() {
                self.seal_graph(graph.as_bytes());
            }
        }
        Ok(())
    }

    /// What verification of this container cannot vouch for, in words.
    /// Empty when the index covers the graph it names.
    pub fn uncovered(&self) -> Vec<String> {
        self.system_graph
            .iter()
            .filter(|_| self.system_graph_sha256.is_none())
            .map(|name| format!("{name} (the index records no digest for it)"))
            .collect()
    }
}

/// Read the graph file `name`, refusing bytes the index does not describe.
/// `declared` is the index's digest; without one there is nothing to check.
pub(crate) fn read_graph(
    root: &Path,
    name: &str,
    declared: Option<&str>,
) -> Result<String, VindexError> {
    let path = super::container_path::resolve(root, name)?;
    let graph = std::fs::read_to_string(path)
        .map_err(|e| VindexError::Parse(format!("read {name}: {e}")))?;
    let actual = hash_bytes(graph.as_bytes());
    match declared {
        Some(declared) if declared != actual => Err(VindexError::Parse(format!(
            "`{name}` hashes {actual}, the index says {declared}: this graph is not the one \
                 the container was written with, so what it would compute is unknown. Either the \
                 file changed, or larql 0.5.0 or earlier rewrote this container with `represent` \
                 or a weight patch; repeat that step from the original container with this release"
        ))),
        _ => Ok(graph),
    }
}

#[cfg(test)]
mod tests;
