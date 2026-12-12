//! `system_graph.json`, schema 7: what is computed.

use larql_program::ir::Declaration;
use serde::{Deserialize, Serialize};

use super::{refuse, OPERANDS_OBJECT, PROGRAM_FORM, PROGRAM_GRAPH_SCHEMA};
use crate::VindexError;

/// The only component role this form defines.
pub const COMPUTATIONAL_PROGRAM: &str = "computational_program";

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProgramGraph {
    /// Always [`PROGRAM_GRAPH_SCHEMA`].
    pub schema: u32,
    /// Always [`PROGRAM_FORM`].
    pub form: String,
    pub components: Vec<ProgramComponent>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProgramComponent {
    pub id: String,
    pub role: String,
    /// Where the model came from, as its converter recorded it. Not checked
    /// against anything: this container cannot know.
    #[serde(default, skip_serializing_if = "serde_json::Value::is_null")]
    pub source: serde_json::Value,
    /// The object whose tensors are the operands, by the same names.
    pub operands: String,
    pub declaration: Declaration,
}

/// Just enough to refuse a graph by name before reading the rest of it.
#[derive(Deserialize)]
struct Probe {
    schema: Option<u32>,
    #[serde(default)]
    components: Vec<RoleProbe>,
}

#[derive(Deserialize)]
struct RoleProbe {
    role: Option<String>,
}

impl ProgramGraph {
    pub fn parse(text: &[u8]) -> Result<Self, VindexError> {
        let probe: Probe =
            serde_json::from_slice(text).map_err(|e| refuse(format!("system graph: {e}")))?;
        match probe.schema {
            Some(PROGRAM_GRAPH_SCHEMA) => {}
            found => {
                return Err(refuse(format!(
                    "its system graph is schema {found:?}; index version 5 needs schema \
                     {PROGRAM_GRAPH_SCHEMA}. The two versions are never mixed"
                )))
            }
        }
        let other = probe
            .components
            .iter()
            .find(|c| c.role.as_deref() != Some(COMPUTATIONAL_PROGRAM));
        if let Some(c) = other {
            return Err(refuse(format!(
                "a component has role {:?}; a container with a program holds no other kind of \
                 component yet",
                c.role
            )));
        }
        let graph: Self =
            serde_json::from_slice(text).map_err(|e| refuse(format!("system graph: {e}")))?;
        graph.validate()?;
        Ok(graph)
    }

    fn validate(&self) -> Result<(), VindexError> {
        if self.form != PROGRAM_FORM {
            return Err(refuse(format!(
                "form {:?} is not {PROGRAM_FORM}",
                self.form
            )));
        }
        let [component] = &self.components[..] else {
            return Err(refuse(format!(
                "{} components; exactly one is supported",
                self.components.len()
            )));
        };
        if component.operands != OPERANDS_OBJECT {
            return Err(refuse(format!(
                "operands are in object {:?}, not {OPERANDS_OBJECT}",
                component.operands
            )));
        }
        Ok(())
    }

    /// The one component. [`Self::parse`] made sure of it.
    pub fn component(&self) -> &ProgramComponent {
        &self.components[0]
    }
}
