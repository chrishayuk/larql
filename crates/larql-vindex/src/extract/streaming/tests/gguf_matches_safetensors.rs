//! A GGUF extracts to the vindex its safetensors checkpoint extracts to.

use std::collections::BTreeMap;
use std::path::Path;

use super::fixture::*;
use crate::config::dtype::StorageDtype;
use crate::config::types::QuantFormat;
use crate::extract::callbacks::SilentBuildCallbacks;
use crate::format::filenames::{DOWN_META_BIN, EMBEDDINGS_BIN, GATE_VECTORS_BIN, INDEX_JSON};
use crate::format::weights::{KquantWriteOptions, WriteWeightsOptions};
use crate::{ExtractLevel, VindexError};

const NAME: &str = "test/parity";
const TOP_K: usize = 3;

fn tokenizer() -> tokenizers::Tokenizer {
    tokenizers::Tokenizer::from_bytes(TOKENIZER.as_bytes()).unwrap()
}

/// `larql extract` at browse level: neither format is loaded whole.
fn stream(input: &Path, out: &Path) -> Result<(), VindexError> {
    crate::build_vindex_streaming(
        input,
        &tokenizer(),
        NAME,
        out,
        TOP_K,
        0,
        ExtractLevel::Browse,
        StorageDtype::F32,
        QuantFormat::None,
        WriteWeightsOptions::default(),
        KquantWriteOptions::default(),
        false,
        crate::ExtractionRequest::Legacy,
        None,
        &mut SilentBuildCallbacks,
    )
}

/// `larql extract` with weights, which loads a GGUF into memory first.
fn load_and_build(input: &Path, out: &Path) {
    let weights = larql_models::load_model_dir_validated(input).unwrap();
    let level = ExtractLevel::Inference;
    let callbacks = &mut SilentBuildCallbacks;
    let dtype = StorageDtype::F32;
    crate::build_vindex(
        &weights,
        &tokenizer(),
        NAME,
        out,
        TOP_K,
        level,
        dtype,
        callbacks,
    )
    .unwrap();
    let options = WriteWeightsOptions {
        level,
        ..Default::default()
    };
    crate::write_model_weights_with_opts(&weights, out, callbacks, options).unwrap();
}

/// Every file of a vindex, with the index's record of when it was made and
/// the checksums that cover it left out.
fn contents(dir: &Path) -> (BTreeMap<String, Vec<u8>>, serde_json::Value) {
    let mut files: BTreeMap<String, Vec<u8>> = std::fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap())
        .map(|entry| {
            let name = entry.file_name().into_string().unwrap();
            (name, std::fs::read(entry.path()).unwrap())
        })
        .collect();
    let index = files.remove(INDEX_JSON).unwrap();
    let mut index: serde_json::Value = serde_json::from_slice(&index).unwrap();
    let fields = index.as_object_mut().unwrap();
    fields.remove("source");
    fields.remove("checksums");
    (files, index)
}

fn assert_same_vindex(a: &Path, b: &Path) {
    let ((a_files, a_index), (b_files, b_index)) = (contents(a), contents(b));
    assert_eq!(a_index, b_index);
    let names = |files: &BTreeMap<String, Vec<u8>>| files.keys().cloned().collect::<Vec<_>>();
    assert_eq!(names(&a_files), names(&b_files));
    for (name, bytes) in &a_files {
        assert!(*bytes == b_files[name], "{name} differs");
    }
}

fn assert_extracts_alike(model: &Model) {
    let root = tempfile::tempdir().unwrap();
    let safetensors = model.save_safetensors(root.path());
    let gguf = model.save_gguf(root.path());
    let out = |name: &str| root.path().join(name);

    stream(&safetensors, &out("browse-a")).unwrap();
    stream(&gguf, &out("browse-b")).unwrap();
    assert_same_vindex(&out("browse-a"), &out("browse-b"));
    for name in [GATE_VECTORS_BIN, EMBEDDINGS_BIN, DOWN_META_BIN] {
        assert!(out("browse-b").join(name).is_file(), "{name}");
    }

    load_and_build(&safetensors, &out("weights-a"));
    load_and_build(&gguf, &out("weights-b"));
    assert_same_vindex(&out("weights-a"), &out("weights-b"));
}

/// The rotary scaling is stated only by a tensor in the GGUF, and has to
/// reach the index: a reader would otherwise run plain RoPE.
#[test]
fn a_llama_style_gguf_with_unequal_head_counts() {
    assert_extracts_alike(&Model::llama());
}

#[test]
fn a_gemma_style_gguf_with_norm_offsets() {
    assert_extracts_alike(&Model::gemma());
}

/// The dense FFN beside them would extract, and the experts would be gone.
#[test]
fn stacked_experts_are_refused_before_anything_is_written() {
    let mut model = Model::llama();
    let dims = [HIDDEN, FFN, 2];
    model.gguf_only(
        "blk.0.ffn_gate_exps.weight",
        &dims.map(|d| d as u64),
        &vec![0.0; dims.iter().product()],
    );
    let root = tempfile::tempdir().unwrap();
    let out = root.path().join("out");
    let err = stream(&model.save_gguf(root.path()), &out)
        .unwrap_err()
        .to_string();
    assert!(err.contains("blk.0.ffn_gate_exps.weight"), "{err}");
    assert!(err.contains("3 dimensions"), "{err}");
    assert!(err.contains("safetensors"), "{err}");
    assert!(!out.exists());
}

#[test]
fn a_tensor_with_an_unknown_name_is_refused() {
    let mut model = Model::llama();
    model.gguf_only("blk.0.attn_mystery.weight", &[1], &[0.0]);
    let root = tempfile::tempdir().unwrap();
    let out = root.path().join("out");
    let err = stream(&model.save_gguf(root.path()), &out).unwrap_err();
    assert!(err.to_string().contains("blk.0.attn_mystery.weight"));
    assert!(!out.exists());
}
