//! What the safetensors loader cannot use, it refuses or records.

use super::*;

/// Split the minimal model over two shards, with the index naming a third.
fn sharded_dir(dir: &Path, indexed: &[&str]) {
    write_model_dir(dir, &minimal_tensors());
    std::fs::remove_file(dir.join("model.safetensors")).unwrap();
    let tensors = minimal_tensors();
    std::fs::write(dir.join("a.safetensors"), make_safetensors(&tensors[..1])).unwrap();
    std::fs::write(dir.join("b.safetensors"), make_safetensors(&tensors[1..])).unwrap();
    let weight_map: serde_json::Map<String, serde_json::Value> = indexed
        .iter()
        .enumerate()
        .map(|(i, file)| (format!("tensor_{i}"), serde_json::json!(file)))
        .collect();
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::json!({ "weight_map": weight_map }).to_string(),
    )
    .unwrap();
}

#[test]
fn a_directory_missing_an_indexed_shard_is_refused() {
    let dir = TempDir::new().unwrap();
    sharded_dir(dir.path(), &["a.safetensors", "b.safetensors"]);
    load_model_dir(dir.path()).expect("every indexed shard is present");

    sharded_dir(
        dir.path(),
        &["a.safetensors", "b.safetensors", "c.safetensors"],
    );
    let err = load_model_dir(dir.path()).err().unwrap().to_string();
    assert!(err.contains("c.safetensors"), "{err}");
    assert!(!err.contains("a.safetensors"), "{err}");
}

/// Raw integer codes are not weights; loading them as numbers gave a model
/// that ran and answered nonsense.
#[test]
fn an_int8_weight_is_refused_by_name() {
    let dir = TempDir::new().unwrap();
    let mut entries = minimal_tensors();
    entries.push((
        "layers.0.self_attn.q_proj.weight",
        "I8",
        &[4, 4],
        vec![1u8; 16],
    ));
    write_model_dir(dir.path(), &entries);
    let err = load_model_dir(dir.path()).err().unwrap().to_string();
    assert!(err.contains("q_proj.weight") && err.contains("I8"), "{err}");
}

#[test]
fn a_tensor_of_higher_rank_is_recorded_as_skipped() {
    for mxfp4 in [false, true] {
        let dir = TempDir::new().unwrap();
        let stacked: (&str, &str, &[usize], Vec<u8>) =
            ("patch.weight", "F32", &[2, 2, 2], f32_bytes(&[1.0; 8]));
        if mxfp4 {
            gpt_oss_dir(dir.path(), &[stacked]);
        } else {
            let mut entries = minimal_tensors();
            entries.push(stacked);
            write_model_dir(dir.path(), &entries);
        }
        let weights = load_model_dir(dir.path()).unwrap();
        assert_eq!(
            weights.skipped_tensors,
            [("patch.weight".to_string(), "F32 rank 3".to_string())]
        );
    }
}

/// The packed expert tensors are consumed, not carried along as raw integers.
#[test]
fn packed_expert_sources_leave_no_trace_beside_the_decoded_experts() {
    let dir = TempDir::new().unwrap();
    gpt_oss_dir(dir.path(), &[]);
    let weights = load_model_dir(dir.path()).unwrap();
    assert!(
        weights.skipped_tensors.is_empty(),
        "{:?}",
        weights.skipped_tensors
    );
    assert!(!weights
        .tensors
        .keys()
        .any(|k| k.contains("_blocks") || k.contains("_scales")));
    let down = "layers.0.block_sparse_moe.experts.0.w2.weight";
    assert_eq!(weights.tensors[down].shape(), &[4, 32]);
}
