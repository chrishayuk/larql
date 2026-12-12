//! Writing a container. Nothing is converted: an operand's bytes are written
//! in the type its declaration gives.

use std::collections::BTreeMap;
use std::path::Path;

use larql_program::ir::Declaration;
use larql_program::{admit, Data, Limits, Value};

use super::{
    refuse, ProgramComponent, ProgramGraph, ProgramIndex, SegmentEntry, VocabularyEntry,
    COMPUTATIONAL_PROGRAM, OPERANDS_OBJECT, PROGRAM_FORM, PROGRAM_GRAPH_SCHEMA,
    PROGRAM_INDEX_VERSION,
};
use crate::format::filenames::INDEX_JSON;
use crate::format::vindex3::container_path::prepare_write;
use crate::format::vindex3::encode::segment::{write_segment, PlannedTensor};
use crate::VindexError;

const GRAPH_FILE: &str = "system_graph.json";
const OPERANDS_FILE: &str = "segments/operands.bin";
const VOCABULARY_FILE: &str = "vocabulary.txt";

/// Tokens in id order, and the ids that have none.
#[derive(Clone, Debug)]
pub struct Vocabulary<'a> {
    pub tokens: &'a [String],
    pub special: BTreeMap<String, usize>,
}

pub struct ProgramSource<'a> {
    pub model: &'a str,
    /// Recorded, not checked.
    pub source: serde_json::Value,
    pub declaration: Declaration,
    pub operands: &'a BTreeMap<String, Value>,
    pub vocabulary: Option<Vocabulary<'a>>,
}

pub(super) fn representation_id() -> String {
    format!("{OPERANDS_OBJECT}@stored")
}

pub(super) fn dtype_name(dtype: larql_program::ir::DType) -> &'static str {
    use larql_program::ir::DType;
    match dtype {
        DType::F64 => "F64",
        DType::F32 => "F32",
        DType::I64 => "I64",
    }
}

/// Write `source` into `out`, which must be empty or absent. The program is
/// admitted first, so a container is never written that would not open.
pub fn write_program_container(
    out: &Path,
    source: ProgramSource<'_>,
    limits: Limits,
) -> Result<(), VindexError> {
    if std::fs::read_dir(out).is_ok_and(|mut d| d.next().is_some()) {
        return Err(refuse(format!("{} is not empty", out.display())));
    }
    let admitted = admit(source.declaration, limits).map_err(refuse)?;
    let declaration = admitted.declaration().clone();
    if !source.operands.keys().eq(declaration.operands.keys()) {
        return Err(refuse("the operands given are not the operands declared"));
    }
    for (name, declared) in &declaration.operands {
        let given = &source.operands[name];
        if given.dtype() != declared.dtype || given.shape != declared.shape {
            return Err(refuse(format!("operand {name} is not what is declared")));
        }
    }
    std::fs::create_dir_all(out)?;

    let planned = declaration
        .operands
        .iter()
        .map(|(name, o)| PlannedTensor {
            relative_name: name.clone(),
            source_name: name.clone(),
            dtype: dtype_name(o.dtype).to_string(),
            shape: o.shape.clone(),
            len: (source.operands[name].len() * o.dtype.width()) as u64,
        })
        .collect();
    let path = prepare_write(out, OPERANDS_FILE)?;
    let written = write_segment(&path, &representation_id(), planned, |name, file, hash| {
        let bytes: Vec<u8> = match &source.operands[name].data {
            Data::F64(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Data::F32(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Data::I64(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        };
        file.write_all(&bytes)?;
        hash(&bytes);
        Ok(bytes.len() as u64)
    })?;

    let graph = ProgramGraph {
        schema: PROGRAM_GRAPH_SCHEMA,
        form: PROGRAM_FORM.to_string(),
        components: vec![ProgramComponent {
            id: "target".to_string(),
            role: COMPUTATIONAL_PROGRAM.to_string(),
            source: source.source,
            operands: OPERANDS_OBJECT.to_string(),
            declaration,
        }],
    };
    let graph = json(&graph)?;
    std::fs::write(prepare_write(out, GRAPH_FILE)?, &graph)?;

    let vocabulary = match source.vocabulary {
        None => None,
        Some(Vocabulary { tokens, special }) => {
            if tokens.iter().any(|t| t.contains(['\n', '\r'])) {
                return Err(refuse("a token holds a line break"));
            }
            let text: String = tokens.iter().flat_map(|t| [t.as_str(), "\n"]).collect();
            std::fs::write(prepare_write(out, VOCABULARY_FILE)?, &text)?;
            Some(VocabularyEntry {
                file: VOCABULARY_FILE.to_string(),
                size: tokens.len(),
                sha256: larql_program::identity::sha256(text.as_bytes()),
                special,
            })
        }
    };
    let index = ProgramIndex {
        version: PROGRAM_INDEX_VERSION,
        form: PROGRAM_FORM.to_string(),
        model: source.model.to_string(),
        system_graph: GRAPH_FILE.to_string(),
        system_graph_sha256: larql_program::identity::sha256(&graph),
        segments: BTreeMap::from([(
            OPERANDS_OBJECT.to_string(),
            SegmentEntry {
                file: OPERANDS_FILE.to_string(),
                tensor_count: written.tensor_count,
                payload_bytes: written.payload_bytes,
                payload_sha256: written.payload_sha256,
                segment_sha256: written.segment_sha256,
            },
        )]),
        vocabulary,
    };
    // last: a container with no index is not a container
    std::fs::write(prepare_write(out, INDEX_JSON)?, json(&index)?)?;
    Ok(())
}

fn json(x: &impl serde::Serialize) -> Result<Vec<u8>, VindexError> {
    let mut bytes = serde_json::to_vec_pretty(x).map_err(refuse)?;
    bytes.push(b'\n');
    Ok(bytes)
}
