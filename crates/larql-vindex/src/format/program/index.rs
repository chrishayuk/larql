//! `index.json`, version 5.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Every other file of the container, and the digest of each. Unknown fields
/// are refused: a field a reader ignores is a meaning it loses.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProgramIndex {
    /// Always [`PROGRAM_INDEX_VERSION`](super::PROGRAM_INDEX_VERSION).
    pub version: u32,
    /// Always [`PROGRAM_FORM`](super::PROGRAM_FORM).
    pub form: String,
    pub model: String,
    pub system_graph: String,
    /// Lowercase hex SHA-256 of the graph file's bytes as written. Required:
    /// the graph is where the computation is declared.
    pub system_graph_sha256: String,
    /// By object id.
    pub segments: BTreeMap<String, SegmentEntry>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vocabulary: Option<VocabularyEntry>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SegmentEntry {
    pub file: String,
    pub tensor_count: usize,
    pub payload_bytes: u64,
    pub payload_sha256: String,
    pub segment_sha256: String,
}

/// Tokens in id order, one per line, UTF-8. Every id the program takes is
/// either a line of the file or one of `special`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VocabularyEntry {
    pub file: String,
    pub size: usize,
    pub sha256: String,
    /// Ids that have no text, by what they are for: `end`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub special: BTreeMap<String, usize>,
}
