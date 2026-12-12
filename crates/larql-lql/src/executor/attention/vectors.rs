//! A vector capture: one vector per position, read by `IMPORT CAPTURE` and named in a `FROM` value.
//!
//! LQL does not compute these. They are data from outside the run — a value captured in another context, a
//! random control of matched norm — written by whatever analysis chose them, as a capture file whose entries
//! carry `position`. Importing checks each vector's hash, that it is finite, and that no position repeats; a
//! value that names the capture at a position the file does not hold is refused, never zero-filled.

use std::sync::Arc;

use larql_vindex::format::vindex3::opplan::exec::intervene::vector_sha256;
use larql_vindex::format::vindex3::opplan::exec::intervene_expr::Vector;
use serde::{Deserialize, Serialize};

use super::names::CaptureData;
use crate::error::LqlError;
use crate::executor::Session;

/// `{"captures": [{"position": 0, "values": […], "sha256": "…"}, …]}`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct VectorsFile {
    pub(crate) captures: Vec<VectorEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct VectorEntry {
    pub(crate) position: usize,
    pub(crate) values: Vec<f32>,
    pub(crate) sha256: String,
}

impl VectorsFile {
    /// Refuse a tampered or non-finite vector, a repeated position, or vectors of different widths.
    pub(crate) fn check(&self, input: &str) -> Result<(), LqlError> {
        let mut seen = std::collections::BTreeSet::new();
        let width = self.captures.first().map_or(0, |e| e.values.len());
        for entry in &self.captures {
            if !seen.insert(entry.position) {
                return Err(LqlError::Execution(format!(
                    "{input}: position {} appears twice",
                    entry.position
                )));
            }
            if entry.values.len() != width {
                return Err(LqlError::Execution(format!(
                    "{input}: the vector at position {} is {} wide; the first is {width}",
                    entry.position,
                    entry.values.len()
                )));
            }
            if vector_sha256(&entry.values) != entry.sha256 {
                return Err(LqlError::Execution(format!(
                    "{input} is not what it says: the vector at position {} does not hash to its sha256",
                    entry.position
                )));
            }
            entry.vector(input)?;
        }
        Ok(())
    }

    fn at(&self, position: usize) -> Option<&VectorEntry> {
        self.captures.iter().find(|e| e.position == position)
    }
}

impl VectorEntry {
    fn vector(&self, input: &str) -> Result<Vector, LqlError> {
        Vector::new(self.values.clone(), self.sha256.clone())
            .map_err(|e| LqlError::Execution(format!("{input}: position {}: {e}", self.position)))
    }
}

impl Session {
    /// The vector a capture holds at a position, refused for another kind of capture or a position it lacks.
    pub(super) fn vector_at(&self, name: &str, position: usize) -> Result<Arc<Vector>, LqlError> {
        let named = self.named_capture(name)?;
        let CaptureData::Vectors(file) = &named.data else {
            return Err(LqlError::Execution(format!(
                "{name} holds {}, not vectors by position: IMPORT CAPTURE a file whose entries carry `position`",
                named.data.kind()
            )));
        };
        let entry = file.at(position).ok_or_else(|| {
            LqlError::Execution(format!(
                "{name} holds no vector at position {position}; the edit applies there"
            ))
        })?;
        Ok(Arc::new(entry.vector(name)?))
    }
}
