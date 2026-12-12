//! Opening a container. Every file is held to its digest before it is
//! believed, and the program is admitted before any operand is read.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use larql_program::ir::DType;
use larql_program::{admit, identity::sha256, Admitted, Data, Limits, Tensor, Value};

use super::write::{dtype_name, representation_id};
use super::{
    refuse, ProgramGraph, ProgramIndex, OPERANDS_OBJECT, PROGRAM_FORM, PROGRAM_INDEX_VERSION,
};
use crate::format::filenames::INDEX_JSON;
use crate::format::vindex3::container_path::resolve;
use crate::format::vindex3::encode::segment::SegmentHeader;
use crate::VindexError;

/// The segment framing's length prefix.
const PREFIX: usize = 8;

/// An opened container: coherent, digested and admitted. Its operands are
/// still on disk.
pub struct ProgramContainer {
    root: PathBuf,
    index: ProgramIndex,
    graph: ProgramGraph,
    admitted: Admitted,
    model_id: String,
}

#[derive(serde::Deserialize)]
struct Version {
    version: Option<u32>,
}

/// Whether `root` declares this form's index version. Says nothing about
/// whether the rest of it is sound.
pub fn is_program_container(root: &Path) -> Result<bool, VindexError> {
    let text = std::fs::read(root.join(INDEX_JSON))?;
    let v: Version = serde_json::from_slice(&text).map_err(refuse)?;
    Ok(v.version == Some(PROGRAM_INDEX_VERSION))
}

impl ProgramContainer {
    pub fn open(root: &Path, limits: Limits) -> Result<Self, VindexError> {
        let text = std::fs::read(root.join(INDEX_JSON))?;
        let found: Version = serde_json::from_slice(&text).map_err(refuse)?;
        if found.version != Some(PROGRAM_INDEX_VERSION) {
            return Err(refuse(format!(
                "{INDEX_JSON} declares version {:?}; a declared program has version \
                 {PROGRAM_INDEX_VERSION}",
                found.version
            )));
        }
        let index: ProgramIndex =
            serde_json::from_slice(&text).map_err(|e| refuse(format!("{INDEX_JSON}: {e}")))?;
        if index.form != PROGRAM_FORM {
            return Err(refuse(format!(
                "form {:?} is not {PROGRAM_FORM}",
                index.form
            )));
        }
        if !index.segments.keys().eq([OPERANDS_OBJECT]) {
            return Err(refuse(format!(
                "its segments are {:?}; exactly [{OPERANDS_OBJECT:?}] is supported",
                index.segments.keys().collect::<Vec<_>>()
            )));
        }
        let graph = checked(root, &index.system_graph, &index.system_graph_sha256)?;
        let graph = ProgramGraph::parse(&graph)?;
        let admitted = admit(graph.component().declaration.clone(), limits).map_err(refuse)?;
        Ok(Self {
            root: root.to_path_buf(),
            // the index names every file's digest, so its own names the model
            model_id: sha256(&text),
            index,
            graph,
            admitted,
        })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }
    pub fn index(&self) -> &ProgramIndex {
        &self.index
    }
    pub fn graph(&self) -> &ProgramGraph {
        &self.graph
    }
    pub fn admitted(&self) -> &Admitted {
        &self.admitted
    }
    /// SHA-256 of `index.json`: program, numbers, operands and vocabulary. A
    /// continuation names this.
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    /// Tokens in id order, if the container holds them.
    pub fn vocabulary(&self) -> Result<Option<Vec<String>>, VindexError> {
        let Some(entry) = &self.index.vocabulary else {
            return Ok(None);
        };
        let text = String::from_utf8(checked(&self.root, &entry.file, &entry.sha256)?)
            .map_err(|_| refuse("the vocabulary is not UTF-8"))?;
        let tokens: Vec<String> = text
            .strip_suffix('\n')
            .unwrap_or(&text)
            .split('\n')
            .map(String::from)
            .collect();
        if tokens.len() != entry.size {
            return Err(refuse(format!(
                "the vocabulary holds {} tokens, not {}",
                tokens.len(),
                entry.size
            )));
        }
        Ok(Some(tokens))
    }

    /// Read, check and decode every operand, each in its declared type.
    pub fn operands(&self) -> Result<BTreeMap<String, Value>, VindexError> {
        let entry = &self.index.segments[OPERANDS_OBJECT];
        let bytes = checked(&self.root, &entry.file, &entry.segment_sha256)?;
        let (header, payload) = split(&bytes)?;
        if header.representation != representation_id() {
            return Err(refuse(format!(
                "the segment holds {:?}, not {:?}",
                header.representation,
                representation_id()
            )));
        }
        if payload.len() as u64 != entry.payload_bytes || sha256(payload) != entry.payload_sha256 {
            return Err(refuse("the operand payload is not what the index says"));
        }
        let declared = &self.admitted.declaration().operands;
        if header.tensors.len() != entry.tensor_count
            || !header.tensors.iter().map(|t| &t.name).eq(declared.keys())
        {
            return Err(refuse(
                "the segment's tensors are not the declared operands, one for one",
            ));
        }
        let mut out = BTreeMap::new();
        let mut at = 0usize;
        for (stored, (name, operand)) in header.tensors.iter().zip(declared) {
            if stored.dtype != dtype_name(operand.dtype) || stored.shape != operand.shape {
                return Err(refuse(format!(
                    "operand {name} is stored as {} {:?}, declared as {} {:?}",
                    stored.dtype,
                    stored.shape,
                    dtype_name(operand.dtype),
                    operand.shape
                )));
            }
            // admission bounded the product of this shape
            let len = operand.shape.iter().product::<usize>() * operand.dtype.width();
            let end = at + len;
            if stored.offset != at as u64 || stored.len != len as u64 || end > payload.len() {
                return Err(refuse(format!("operand {name} is not where it should be")));
            }
            let data = decode(operand.dtype, &payload[at..end]);
            let tensor = Tensor::new(operand.shape.clone(), data).map_err(refuse)?;
            out.insert(name.clone(), Arc::new(tensor));
            at = end;
        }
        if at != payload.len() {
            return Err(refuse("the segment holds bytes no operand claims"));
        }
        Ok(out)
    }

    /// Everything that can be checked without running the program.
    pub fn verify(&self) -> Result<(), VindexError> {
        self.operands()?;
        if let (Some(tokens), Some(entry)) = (self.vocabulary()?, &self.index.vocabulary) {
            let step = &self.admitted.program().entries["step"];
            let below = step.input.as_ref().map_or(0, |i| i.below);
            let mut ids: Vec<usize> = (0..tokens.len()).collect();
            ids.extend(entry.special.values());
            ids.sort_unstable();
            if !ids.iter().copied().eq(0..below) {
                return Err(refuse(format!(
                    "{} tokens and special ids {:?} are not the ids below {below}, once each",
                    tokens.len(),
                    entry.special
                )));
            }
        }
        Ok(())
    }
}

/// A named file's bytes, if they hash to `digest`.
fn checked(root: &Path, name: &str, digest: &str) -> Result<Vec<u8>, VindexError> {
    let bytes = std::fs::read(resolve(root, name)?)?;
    let found = sha256(&bytes);
    if found != digest {
        return Err(refuse(format!(
            "{name} hashes {found}, the index says {digest:?}"
        )));
    }
    Ok(bytes)
}

fn split(bytes: &[u8]) -> Result<(SegmentHeader, &[u8]), VindexError> {
    let short = || refuse("the segment is shorter than its header says");
    let (prefix, rest) = bytes.split_first_chunk::<PREFIX>().ok_or_else(short)?;
    let len = usize::try_from(u64::from_le_bytes(*prefix)).map_err(|_| short())?;
    let (header, payload) = rest.split_at_checked(len).ok_or_else(short)?;
    let header = serde_json::from_slice(header)
        .map_err(|e| refuse(format!("the segment header does not parse: {e}")))?;
    Ok((header, payload))
}

fn decode(dtype: DType, bytes: &[u8]) -> Data {
    match dtype {
        DType::F64 => Data::F64(
            bytes
                .as_chunks()
                .0
                .iter()
                .map(|c| f64::from_le_bytes(*c))
                .collect(),
        ),
        DType::F32 => Data::F32(
            bytes
                .as_chunks()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect(),
        ),
        DType::I64 => Data::I64(
            bytes
                .as_chunks()
                .0
                .iter()
                .map(|c| i64::from_le_bytes(*c))
                .collect(),
        ),
    }
}
