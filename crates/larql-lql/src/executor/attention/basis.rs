//! A basis capture: orthonormal directions, read by `IMPORT CAPTURE` and used by `PROJECT(<value> ONTO <name>)`.
//!
//! LQL does not compute a basis. A basis is data (principal directions of captured values, a probe's weights, a
//! random control), written by whatever analysis chose it as a capture file whose entries carry `direction`.
//! Importing it checks each direction's hash and that the set is orthonormal, so a projection is what it says.

use std::sync::Arc;

use larql_vindex::format::vindex3::opplan::exec::intervene::vector_sha256;
use larql_vindex::format::vindex3::opplan::exec::intervene_expr::Basis;
use serde::{Deserialize, Serialize};

use super::names::CaptureData;
use crate::error::LqlError;
use crate::executor::Session;

/// `{"captures": [{"direction": 0, "values": […], "sha256": "…"}, …]}`, in direction order.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct BasisFile {
    pub(crate) captures: Vec<BasisEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct BasisEntry {
    pub(crate) direction: usize,
    pub(crate) values: Vec<f32>,
    pub(crate) sha256: String,
}

impl BasisFile {
    /// The file as a basis, or why it is not one: a direction out of order, a tampered direction, or a set that is
    /// not orthonormal. The basis is named by the hash of every direction's bytes, in order.
    pub(crate) fn basis(&self, input: &str) -> Result<Basis, LqlError> {
        for (i, entry) in self.captures.iter().enumerate() {
            if entry.direction != i {
                return Err(LqlError::Execution(format!(
                    "{input}: entry {i} is direction {}; a basis lists its directions 0, 1, … in order",
                    entry.direction
                )));
            }
            if vector_sha256(&entry.values) != entry.sha256 {
                return Err(LqlError::Execution(format!(
                    "{input} is not what it says: basis direction {i} does not hash to its sha256"
                )));
            }
        }
        let rows: Vec<Vec<f32>> = self.captures.iter().map(|e| e.values.clone()).collect();
        let sha = vector_sha256(&rows.concat());
        Basis::new(rows, sha).map_err(|e| LqlError::Execution(format!("{input}: {e}")))
    }
}

impl Session {
    /// The basis a capture holds, refused for any other kind of capture.
    pub(super) fn basis(&self, name: &str) -> Result<Arc<Basis>, LqlError> {
        let named = self.named_capture(name)?;
        let CaptureData::Basis(file) = &named.data else {
            return Err(LqlError::Execution(format!(
                "{name} holds {}, not a basis: IMPORT CAPTURE a file of orthonormal directions",
                named.data.kind()
            )));
        };
        Ok(Arc::new(file.basis(name)?))
    }
}
