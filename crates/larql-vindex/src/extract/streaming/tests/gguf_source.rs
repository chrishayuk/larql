//! What the GGUF source hands a stage is what the HF checkpoint held.

use super::fixture::*;
use crate::error::VindexError;
use crate::extract::streaming::tensor_io::{GgufTensorSource, TensorSource};
use std::path::Path;

fn open(path: &Path) -> TensorSource {
    TensorSource::Gguf(GgufTensorSource::open(path).unwrap())
}

fn assert_reads_as_the_checkpoint(model: &Model) {
    let root = tempfile::tempdir().unwrap();
    let source = open(&model.save_gguf(root.path()));
    for tensor in model.tensors() {
        assert!(source.contains(&tensor.key), "{}", tensor.key);
        let values = if tensor.shape.len() == 1 {
            source.get_vector_f32(&tensor.key).unwrap().unwrap()
        } else {
            let read = source.require_tensor_f32(&tensor.key).unwrap();
            assert_eq!(read.shape(), tensor.shape, "{}", tensor.key);
            read.as_slice().unwrap().to_vec()
        };
        assert!(values == tensor.values, "{} was altered", tensor.key);
    }
}

/// K is grouped by its own head count, not the query one.
#[test]
fn interleaved_rows_return_to_hf_order() {
    assert_reads_as_the_checkpoint(&Model::llama());
}

/// Each norm under its own key, without the one the converter added.
#[test]
fn norms_lose_the_offset_and_keep_their_names() {
    assert_reads_as_the_checkpoint(&Model::gemma());
}

/// Rows are put back in order after the axes are, not before.
#[test]
fn a_transposed_file_reads_the_same() {
    let mut model = Model::llama();
    model.transposed = true;
    assert_reads_as_the_checkpoint(&model);
}

#[test]
fn each_rank_reads_as_itself_and_nothing_is_lent_raw() {
    let root = tempfile::tempdir().unwrap();
    let source = open(&Model::llama().save_gguf(root.path()));
    let (matrix, vector) = ("layers.0.self_attn.q_proj.weight", "norm.weight");
    assert!(source.get_vector_f32(matrix).is_err());
    assert!(source.get_tensor_f32(vector).is_err());
    assert!(source.get_vector_f32("absent").unwrap().is_none());
    assert!(source.get_tensor_f32("absent").unwrap().is_none());
    // Stored Q bytes are interleaved, so lending them would pass that on.
    let err = source.require_raw(matrix).err().unwrap();
    assert!(matches!(err, VindexError::MissingTensor(_)), "{err}");
}

/// Two heads that do not divide the rows into rotary pairs.
#[test]
fn rows_that_cannot_be_put_back_in_order_are_refused() {
    let mut model = Model::llama();
    // A bias follows its weight; this one is a row short.
    let len = HEADS * HEAD_DIM - 1;
    model.gguf_only("blk.0.attn_q.bias", &[len as u64], &vec![0.0; len]);
    let root = tempfile::tempdir().unwrap();
    let source = open(&model.save_gguf(root.path()));
    let err = source
        .get_vector_f32("layers.0.self_attn.q_proj.bias")
        .unwrap_err()
        .to_string();
    assert!(err.contains("23 rows"), "{err}");
}

#[test]
fn a_truncated_file_is_an_error() {
    let root = tempfile::tempdir().unwrap();
    let path = Model::gemma().save_gguf(root.path());
    let bytes = std::fs::read(&path).unwrap();
    std::fs::write(&path, &bytes[..bytes.len() - HIDDEN * 4]).unwrap();
    let read = GgufTensorSource::open(&path)
        .and_then(|source| TensorSource::Gguf(source).get_vector_f32("norm.weight"));
    let err = read.unwrap_err().to_string();
    assert!(err.contains("out of bounds"), "{err}");
}
