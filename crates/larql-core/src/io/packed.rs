//! Packed binary edge format (.larql.pak).
//!
//! Compact, string-interned format optimized for fast loading of runtime graphs.
//!
//! Layout:
//!   Header (32 bytes)
//!   Edge records (32 bytes each, fixed-width)
//!   Metadata section (the graph's own schema and metadata as
//!     length-prefixed JSON, then variable-length JSON per edge)
//!   String table (length-prefixed UTF-8 strings)
//!
//! Version 1 stored confidences and injection scores as f32, in 28-byte
//! records, and held no graph schema or metadata. It is still read.

use std::collections::HashMap;
use std::io::{self, Cursor, Read, Write};
use std::path::Path;

use crate::core::edge::{check_confidence, Edge};
use crate::core::enums::SourceType;
use crate::core::graph::{Graph, GraphError};
use crate::core::schema::Schema;

const MAGIC: [u8; 4] = *b"LARQ";
const FORMAT_VERSION: u16 = 2;
/// The version with f32 scores and no graph attributes.
const FORMAT_VERSION_F32: u16 = 1;
const HEADER_SIZE: usize = 32;
/// Bytes of an edge record's three string indices.
const TRIPLE_SIZE: usize = 12;
/// Bytes of an edge record after its confidence: source, flags, metadata range.
const RECORD_TAIL_SIZE: usize = 12;
/// Width of the length that precedes the graph attributes.
const ATTRIBUTES_LEN_SIZE: usize = 4;
const ATTRIBUTE_SCHEMA: &str = "schema";
const ATTRIBUTE_METADATA: &str = "metadata";
const SOURCE_UNKNOWN: u8 = 0;
const SOURCE_PARAMETRIC: u8 = 1;
const SOURCE_DOCUMENT: u8 = 2;
const SOURCE_INSTALLED: u8 = 3;
const SOURCE_WIKIDATA: u8 = 4;
const SOURCE_MANUAL: u8 = 5;

// ── Scores ──

/// How a format version stores confidences and injection scores.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ScoreWidth {
    F32,
    F64,
}

impl ScoreWidth {
    fn of_version(version: u16) -> Option<Self> {
        match version {
            FORMAT_VERSION_F32 => Some(Self::F32),
            FORMAT_VERSION => Some(Self::F64),
            _ => None,
        }
    }

    fn bytes(self) -> usize {
        match self {
            Self::F32 => std::mem::size_of::<f32>(),
            Self::F64 => std::mem::size_of::<f64>(),
        }
    }

    fn record_size(self) -> usize {
        TRIPLE_SIZE + self.bytes() + RECORD_TAIL_SIZE
    }

    /// A u32 layer, then the score.
    fn injection_size(self) -> usize {
        std::mem::size_of::<u32>() + self.bytes()
    }

    /// Read a score from `bytes`, which the caller sliced to [`Self::bytes`].
    fn read(self, bytes: &[u8]) -> f64 {
        match self {
            Self::F32 => f32::from_le_bytes(bytes.try_into().expect("sliced to 4 bytes")) as f64,
            Self::F64 => f64::from_le_bytes(bytes.try_into().expect("sliced to 8 bytes")),
        }
    }
}

// ── String table ──

struct StringTable {
    strings: Vec<String>,
    index: HashMap<String, u32>,
}

impl StringTable {
    fn new() -> Self {
        Self {
            strings: Vec::new(),
            index: HashMap::new(),
        }
    }

    fn intern(&mut self, s: &str) -> Result<u32, GraphError> {
        if let Some(&idx) = self.index.get(s) {
            return Ok(idx);
        }
        let idx = u32::try_from(self.strings.len())
            .map_err(|_| GraphError::Deserialize("string table exceeds u32 index space".into()))?;
        self.index.insert(s.to_string(), idx);
        self.strings.push(s.to_string());
        Ok(idx)
    }

    fn resolve(&self, idx: u32) -> Option<&str> {
        self.strings.get(idx as usize).map(String::as_str)
    }

    fn write_to(&self, w: &mut impl Write) -> io::Result<()> {
        for s in &self.strings {
            let bytes = s.as_bytes();
            let len = u32::try_from(bytes.len()).map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "string table entry exceeds u32 length",
                )
            })?;
            w.write_all(&len.to_le_bytes())?;
            w.write_all(bytes)?;
        }
        Ok(())
    }

    fn read_from(data: &[u8], count: u64) -> Result<Self, GraphError> {
        let mut table = StringTable::new();
        let mut cursor = Cursor::new(data);

        for _ in 0..count {
            let mut len_buf = [0u8; 4];
            cursor
                .read_exact(&mut len_buf)
                .map_err(|e| GraphError::Deserialize(format!("string table: {e}")))?;
            let len = u32::from_le_bytes(len_buf) as usize;

            // Bound the declared length by the bytes actually present before
            // touching them: a crafted length must not drive an allocation.
            let start = cursor.position() as usize;
            let remaining = data.len().saturating_sub(start);
            if len > remaining {
                return Err(GraphError::Deserialize(format!(
                    "string table: entry declares {len} bytes but {remaining} remain"
                )));
            }
            let end = start + len;
            let s = std::str::from_utf8(&data[start..end])
                .map_err(|e| GraphError::Deserialize(format!("invalid UTF-8: {e}")))?
                .to_owned();
            cursor.set_position(end as u64);

            let idx = table.strings.len() as u32;
            table.index.insert(s.clone(), idx);
            table.strings.push(s);
        }

        Ok(table)
    }
}

// ── Source type encoding ──

fn source_to_u8(s: &SourceType) -> u8 {
    match s {
        SourceType::Unknown => SOURCE_UNKNOWN,
        SourceType::Parametric => SOURCE_PARAMETRIC,
        SourceType::Document => SOURCE_DOCUMENT,
        SourceType::Installed => SOURCE_INSTALLED,
        SourceType::Wikidata => SOURCE_WIKIDATA,
        SourceType::Manual => SOURCE_MANUAL,
    }
}

fn u8_to_source(v: u8) -> Result<SourceType, GraphError> {
    match v {
        SOURCE_UNKNOWN => Ok(SourceType::Unknown),
        SOURCE_PARAMETRIC => Ok(SourceType::Parametric),
        SOURCE_DOCUMENT => Ok(SourceType::Document),
        SOURCE_INSTALLED => Ok(SourceType::Installed),
        SOURCE_WIKIDATA => Ok(SourceType::Wikidata),
        SOURCE_MANUAL => Ok(SourceType::Manual),
        _ => Err(GraphError::Deserialize(format!(
            "invalid source tag in packed edge record: {v}"
        ))),
    }
}

// ── Edge record ──
//
// 32 bytes:
//   subject_idx:  u32 (4)
//   relation_idx: u32 (4)
//   object_idx:   u32 (4)
//   confidence:   f64 (8) — f32 (4) in version 1
//   source:       u8  (1)
//   has_metadata:  u8  (1) — 1 if this edge has metadata in the metadata section
//   has_injection: u8  (1) — 1 if this edge has injection data
//   _padding:      u8  (1)
//   meta_offset:   u32 (4) — offset into metadata section (0 if none)
//   meta_len:      u32 (4) — byte length in metadata section

struct PackedEdgeRecord {
    subj: u32,
    rel: u32,
    obj: u32,
    conf: f64,
    source: u8,
    has_meta: bool,
    has_inj: bool,
    meta_offset: u32,
    meta_len: u32,
}

impl PackedEdgeRecord {
    fn write_to(&self, w: &mut impl Write) -> io::Result<()> {
        w.write_all(&self.subj.to_le_bytes())?;
        w.write_all(&self.rel.to_le_bytes())?;
        w.write_all(&self.obj.to_le_bytes())?;
        w.write_all(&self.conf.to_le_bytes())?;
        w.write_all(&[self.source, self.has_meta as u8, self.has_inj as u8, 0])?;
        w.write_all(&self.meta_offset.to_le_bytes())?;
        w.write_all(&self.meta_len.to_le_bytes())?;
        Ok(())
    }
}

// ── Public API ──

/// Serialize a graph to packed binary bytes.
pub fn to_packed_bytes(graph: &Graph) -> Result<Vec<u8>, GraphError> {
    let mut strings = StringTable::new();
    let edges = graph.edges();

    // First pass: intern all strings and build metadata blobs
    struct EdgeRecord {
        subj: u32,
        rel: u32,
        obj: u32,
        conf: f64,
        source: u8,
        meta_blob: Option<Vec<u8>>,
        inj_blob: Option<Vec<u8>>,
    }

    let mut records: Vec<EdgeRecord> = Vec::with_capacity(edges.len());
    for edge in edges {
        let subj = strings.intern(&edge.subject)?;
        let rel = strings.intern(&edge.relation)?;
        let obj = strings.intern(&edge.object)?;

        let meta_blob = edge
            .metadata
            .as_ref()
            .map(serde_json::to_vec)
            .transpose()
            .map_err(|e| GraphError::Deserialize(format!("metadata serialization failed: {e}")))?;

        let inj_blob = edge
            .injection
            .map(|(layer, score)| -> Result<Vec<u8>, GraphError> {
                let layer = u32::try_from(layer).map_err(|_| {
                    GraphError::Deserialize(format!("injection layer {layer} exceeds u32 range"))
                })?;
                let mut buf = Vec::with_capacity(ScoreWidth::F64.injection_size());
                buf.extend_from_slice(&layer.to_le_bytes());
                buf.extend_from_slice(&score.to_le_bytes());
                Ok(buf)
            })
            .transpose()?;

        records.push(EdgeRecord {
            subj,
            rel,
            obj,
            conf: edge.confidence,
            source: source_to_u8(&edge.source),
            meta_blob,
            inj_blob,
        });
    }

    // Calculate metadata section
    let mut meta_section = graph_attributes(graph)?;
    let mut meta_offsets: Vec<(u32, u32)> = Vec::with_capacity(records.len());
    for rec in &records {
        // Combine metadata + injection into one blob per edge
        let has_meta = rec.meta_blob.is_some();
        let has_inj = rec.inj_blob.is_some();
        if has_meta || has_inj {
            let offset = u32::try_from(meta_section.len()).map_err(|_| {
                GraphError::Deserialize("metadata section offset exceeds u32 range".into())
            })?;
            if let Some(ref blob) = rec.meta_blob {
                meta_section.extend_from_slice(blob);
            }
            if let Some(ref blob) = rec.inj_blob {
                meta_section.extend_from_slice(blob);
            }
            let end = u32::try_from(meta_section.len()).map_err(|_| {
                GraphError::Deserialize("metadata section length exceeds u32 range".into())
            })?;
            // The section only grew since `offset` was read.
            meta_offsets.push((offset, end - offset));
        } else {
            meta_offsets.push((0, 0));
        }
    }

    // Calculate offsets
    let edge_section_size = records.len() * ScoreWidth::F64.record_size();
    let meta_section_offset = HEADER_SIZE + edge_section_size;
    let string_table_offset = meta_section_offset + meta_section.len();

    // Write header
    let total_size = string_table_offset + estimate_string_table_size(&strings);
    let mut buf = Vec::with_capacity(total_size);

    buf.extend_from_slice(&MAGIC);
    buf.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    buf.extend_from_slice(&[0u8; 2]); // flags
    buf.extend_from_slice(&(records.len() as u64).to_le_bytes());
    buf.extend_from_slice(&(strings.strings.len() as u64).to_le_bytes());
    buf.extend_from_slice(&(string_table_offset as u64).to_le_bytes());

    // Write edge records
    for (i, rec) in records.iter().enumerate() {
        let (meta_off, meta_len) = meta_offsets[i];
        let packed = PackedEdgeRecord {
            subj: rec.subj,
            rel: rec.rel,
            obj: rec.obj,
            conf: rec.conf,
            source: rec.source,
            has_meta: rec.meta_blob.is_some(),
            has_inj: rec.inj_blob.is_some(),
            meta_offset: meta_off,
            meta_len,
        };
        packed.write_to(&mut buf).map_err(GraphError::Io)?;
    }

    // Write metadata section
    buf.extend_from_slice(&meta_section);

    // Write string table
    strings.write_to(&mut buf).map_err(GraphError::Io)?;

    Ok(buf)
}

/// Deserialize a graph from packed binary bytes.
pub fn from_packed_bytes(bytes: &[u8]) -> Result<Graph, GraphError> {
    if bytes.len() < HEADER_SIZE {
        return Err(GraphError::Deserialize("file too small for header".into()));
    }

    // Read header
    if bytes[0..4] != MAGIC {
        return Err(GraphError::Deserialize("invalid magic bytes".into()));
    }
    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    let scores = ScoreWidth::of_version(version)
        .ok_or_else(|| GraphError::Deserialize(format!("unsupported format version: {version}")))?;
    let record_size = scores.record_size();
    let flags = u16::from_le_bytes([bytes[6], bytes[7]]);
    if flags != 0 {
        return Err(GraphError::Deserialize(format!(
            "unsupported packed flags: {flags}"
        )));
    }
    let num_edges_u64 = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
    let num_edges: usize = num_edges_u64.try_into().map_err(|_| {
        GraphError::Deserialize(format!(
            "edge count too large for platform: {num_edges_u64}"
        ))
    })?;
    let num_strings = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
    let string_table_offset_u64 = u64::from_le_bytes(bytes[24..32].try_into().unwrap());
    let string_table_offset: usize = string_table_offset_u64.try_into().map_err(|_| {
        GraphError::Deserialize(format!(
            "string table offset too large for platform: {string_table_offset_u64}"
        ))
    })?;
    if string_table_offset > bytes.len() {
        return Err(GraphError::Deserialize(format!(
            "string table offset {string_table_offset} exceeds file length {}",
            bytes.len()
        )));
    }

    let edge_section_size = num_edges
        .checked_mul(record_size)
        .ok_or_else(|| GraphError::Deserialize("edge section size overflow".to_string()))?;
    let edge_section_end = HEADER_SIZE
        .checked_add(edge_section_size)
        .ok_or_else(|| GraphError::Deserialize("edge section end overflow".to_string()))?;
    if edge_section_end > string_table_offset {
        return Err(GraphError::Deserialize(format!(
            "edge section end {edge_section_end} exceeds string table offset {string_table_offset}"
        )));
    }

    // Read string table
    let string_data = &bytes[string_table_offset..];
    let strings = StringTable::read_from(string_data, num_strings)?;

    // Metadata section is between edge records and string table
    let meta_section = &bytes[edge_section_end..string_table_offset];

    // Read edge records
    let mut graph = Graph::new();
    if scores == ScoreWidth::F64 {
        read_graph_attributes(meta_section, &mut graph)?;
    }
    for i in 0..num_edges {
        let offset = HEADER_SIZE + i * record_size;
        let rec = bytes.get(offset..offset + record_size).ok_or_else(|| {
            GraphError::Deserialize(format!("truncated edge record at index {i}"))
        })?;

        let subj_idx = u32::from_le_bytes(rec[0..4].try_into().unwrap());
        let rel_idx = u32::from_le_bytes(rec[4..8].try_into().unwrap());
        let obj_idx = u32::from_le_bytes(rec[8..12].try_into().unwrap());
        let (conf, tail) = rec[TRIPLE_SIZE..].split_at(scores.bytes());
        let conf = check_confidence(scores.read(conf))
            .map_err(|e| GraphError::Deserialize(format!("edge {i}: {e}")))?;
        let source = u8_to_source(tail[0])?;
        let has_meta = tail[1] != 0;
        let has_inj = tail[2] != 0;
        let meta_offset = u32::from_le_bytes(tail[4..8].try_into().unwrap()) as usize;
        let meta_len = u32::from_le_bytes(tail[8..12].try_into().unwrap()) as usize;

        let subject = strings
            .resolve(subj_idx)
            .ok_or_else(|| {
                GraphError::Deserialize(format!("subject string index out of range: {subj_idx}"))
            })?
            .to_string();
        let relation = strings
            .resolve(rel_idx)
            .ok_or_else(|| {
                GraphError::Deserialize(format!("relation string index out of range: {rel_idx}"))
            })?
            .to_string();
        let object = strings
            .resolve(obj_idx)
            .ok_or_else(|| {
                GraphError::Deserialize(format!("object string index out of range: {obj_idx}"))
            })?
            .to_string();

        let mut edge = Edge::new(subject, relation, object)
            .with_confidence(conf)
            .with_source(source);

        if !has_meta && !has_inj {
            if meta_len != 0 {
                return Err(GraphError::Deserialize(format!(
                    "metadata length set without metadata flags at edge index {i}"
                )));
            }
        } else {
            if meta_len == 0 {
                return Err(GraphError::Deserialize(format!(
                    "metadata flags set without payload at edge index {i}"
                )));
            }
            let meta_end = meta_offset.checked_add(meta_len).ok_or_else(|| {
                GraphError::Deserialize(format!("metadata range overflow at edge index {i}"))
            })?;
            if meta_end > meta_section.len() {
                return Err(GraphError::Deserialize(format!(
                    "metadata range {meta_offset}..{meta_end} exceeds metadata section length {} at edge index {i}",
                    meta_section.len()
                )));
            }
            let blob = &meta_section[meta_offset..meta_offset + meta_len];

            let (metadata_blob, injection_blob) = if has_inj {
                if blob.len() < scores.injection_size() {
                    return Err(GraphError::Deserialize(format!(
                        "injection payload is too short at edge index {i}: {} bytes",
                        blob.len()
                    )));
                }
                let metadata_end = blob.len() - scores.injection_size();
                (&blob[..metadata_end], Some(&blob[metadata_end..]))
            } else {
                (blob, None)
            };

            if has_meta {
                if metadata_blob.is_empty() {
                    return Err(GraphError::Deserialize(format!(
                        "metadata flag set with empty metadata JSON at edge index {i}"
                    )));
                }
                edge.metadata = Some(
                    serde_json::from_slice::<HashMap<String, serde_json::Value>>(metadata_blob)
                        .map_err(|e| {
                            GraphError::Deserialize(format!(
                                "invalid metadata JSON at edge index {i}: {e}"
                            ))
                        })?,
                );
            } else if !metadata_blob.is_empty() {
                return Err(GraphError::Deserialize(format!(
                    "metadata bytes present without metadata flag at edge index {i}"
                )));
            }

            if let Some(injection_blob) = injection_blob {
                let inj_layer =
                    u32::from_le_bytes(injection_blob[0..4].try_into().unwrap()) as usize;
                let inj_score = scores.read(&injection_blob[4..]);
                edge.injection = Some((inj_layer, inj_score));
            }
        }

        graph.add_edge(edge);
    }

    Ok(graph)
}

/// Save a graph to a packed binary file.
pub fn save_packed(graph: &Graph, path: impl AsRef<Path>) -> Result<(), GraphError> {
    let bytes = to_packed_bytes(graph)?;
    std::fs::write(path, bytes)?;
    Ok(())
}

/// Load a graph from a packed binary file.
pub fn load_packed(path: impl AsRef<Path>) -> Result<Graph, GraphError> {
    let bytes = std::fs::read(path)?;
    from_packed_bytes(&bytes)
}

/// The graph's own schema and metadata, as they open the metadata section.
/// Zero length says the graph has neither.
fn graph_attributes(graph: &Graph) -> Result<Vec<u8>, GraphError> {
    let schema = &graph.schema;
    if graph.metadata.is_empty() && schema.names().is_empty() && schema.type_rules().is_empty() {
        return Ok(0u32.to_le_bytes().to_vec());
    }
    let json = serde_json::to_vec(&serde_json::json!({
        ATTRIBUTE_SCHEMA: graph.schema.to_json_value(),
        ATTRIBUTE_METADATA: graph.metadata,
    }))
    .map_err(|e| GraphError::Deserialize(format!("graph attributes: {e}")))?;
    let len = u32::try_from(json.len())
        .map_err(|_| GraphError::Deserialize("graph attributes exceed u32 length".into()))?;
    let mut section = len.to_le_bytes().to_vec();
    section.extend_from_slice(&json);
    Ok(section)
}

fn read_graph_attributes(section: &[u8], graph: &mut Graph) -> Result<(), GraphError> {
    let invalid = |why: String| GraphError::Deserialize(format!("graph attributes: {why}"));
    let (len, rest) = section
        .split_first_chunk::<ATTRIBUTES_LEN_SIZE>()
        .ok_or_else(|| invalid("missing".into()))?;
    let len = u32::from_le_bytes(*len) as usize;
    let json = rest
        .get(..len)
        .ok_or_else(|| invalid(format!("{len} bytes declared, {} present", rest.len())))?;
    if json.is_empty() {
        return Ok(());
    }
    let value: serde_json::Value =
        serde_json::from_slice(json).map_err(|e| invalid(e.to_string()))?;
    graph.schema = Schema::from_json_value(&value[ATTRIBUTE_SCHEMA]);
    graph.metadata = serde_json::from_value(value[ATTRIBUTE_METADATA].clone())
        .map_err(|e| invalid(e.to_string()))?;
    Ok(())
}

fn estimate_string_table_size(strings: &StringTable) -> usize {
    strings.strings.iter().map(|s| 4 + s.len()).sum::<usize>()
}

#[cfg(test)]
mod tests;
