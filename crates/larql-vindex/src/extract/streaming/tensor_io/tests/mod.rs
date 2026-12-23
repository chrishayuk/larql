use super::*;
use std::collections::HashMap;
use std::io::Write;

// ── Synthetic safetensors fixture ─────────────────────────────────────
//
// Tests below want to drive `get_tensor_f32` against a real mmap'd
// safetensors file rather than mock the SafeTensors trait. The helper
// here builds a tempfile from a list of `(name, shape, dtype, bytes)`
// entries via `safetensors::tensor::serialize`, mmaps it, and yields
// a single-shard `(MmapShard, tensor_index)` pair the tests can hand
// to `get_tensor_f32` directly.

/// One tensor's raw payload, in the layout the safetensors crate
/// expects (little-endian floats / packed nibble bytes / etc.).
struct FixtureTensor {
    name: String,
    shape: Vec<usize>,
    dtype: safetensors::Dtype,
    bytes: Vec<u8>,
}

/// Write `tensors` to a fresh `.safetensors` file in `dir`, mmap it,
/// and return the `MmapShard` plus a `tensor_index` keyed by the
/// tensor names (single-shard fixtures use the same name for the
/// "logical key" and the safetensors-internal name).
fn write_fixture(
    dir: &std::path::Path,
    tensors: Vec<FixtureTensor>,
) -> (Vec<MmapShard>, HashMap<String, (usize, String)>) {
    let path = dir.join("fixture.safetensors");
    let views: Vec<(String, safetensors::tensor::TensorView<'_>)> = tensors
        .iter()
        .map(|t| {
            (
                t.name.clone(),
                safetensors::tensor::TensorView::new(t.dtype, t.shape.clone(), &t.bytes)
                    .expect("invalid synthetic tensor view"),
            )
        })
        .collect();
    let bytes = safetensors::tensor::serialize(views, None)
        .expect("synthetic fixture serialisation failed");
    let mut f = std::fs::File::create(&path).expect("create fixture");
    f.write_all(&bytes).expect("write fixture");
    f.sync_all().ok();

    let file = std::fs::File::open(&path).expect("reopen fixture");
    let mmap = unsafe { memmap2::Mmap::map(&file).expect("mmap fixture") };
    let mut index = HashMap::new();
    for t in &tensors {
        index.insert(t.name.clone(), (0_usize, t.name.clone()));
    }
    (vec![MmapShard { _file: file, mmap }], index)
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn f16_bytes(values: &[f32]) -> Vec<u8> {
    crate::format::quant::half::encode_f16(values)
}

fn bf16_bytes(values: &[f32]) -> Vec<u8> {
    crate::format::quant::half::encode_bf16(values)
}

// ── get_tensor_f32 ────────────────────────────────────────────────────

#[test]
fn get_tensor_f32_returns_none_when_key_missing() {
    let dir = tempfile::tempdir().unwrap();
    let (shards, index) = write_fixture(
        dir.path(),
        vec![FixtureTensor {
            name: "present.weight".to_string(),
            shape: vec![2, 2],
            dtype: safetensors::Dtype::F32,
            bytes: f32_bytes(&[1.0, 2.0, 3.0, 4.0]),
        }],
    );
    let out = get_tensor_f32(&shards, &index, "missing.key").unwrap();
    assert!(out.is_none(), "missing logical key must return Ok(None)");
}

#[test]
fn get_tensor_f32_decodes_f32_tensor() {
    let dir = tempfile::tempdir().unwrap();
    let values = [0.5f32, -1.25, 3.0, -4.75];
    let (shards, index) = write_fixture(
        dir.path(),
        vec![FixtureTensor {
            name: "w.f32".to_string(),
            shape: vec![2, 2],
            dtype: safetensors::Dtype::F32,
            bytes: f32_bytes(&values),
        }],
    );
    let arr = get_tensor_f32(&shards, &index, "w.f32").unwrap().unwrap();
    assert_eq!(arr.shape(), &[2, 2]);
    assert_eq!(arr.as_slice().unwrap(), values);
}

#[test]
fn get_tensor_f32_decodes_f16_tensor() {
    let dir = tempfile::tempdir().unwrap();
    // f16 representable values — exact round-trip through half::f16.
    let values = [0.5f32, -1.0, 2.0, 0.0];
    let (shards, index) = write_fixture(
        dir.path(),
        vec![FixtureTensor {
            name: "w.f16".to_string(),
            shape: vec![2, 2],
            dtype: safetensors::Dtype::F16,
            bytes: f16_bytes(&values),
        }],
    );
    let arr = get_tensor_f32(&shards, &index, "w.f16").unwrap().unwrap();
    assert_eq!(arr.shape(), &[2, 2]);
    for (got, want) in arr.as_slice().unwrap().iter().zip(values.iter()) {
        assert!((got - want).abs() < 1e-3, "{got} != {want} (f16 rt)");
    }
}

#[test]
fn get_tensor_f32_decodes_bf16_tensor() {
    let dir = tempfile::tempdir().unwrap();
    let values = [1.0f32, -2.0, 4.0, 0.5];
    let (shards, index) = write_fixture(
        dir.path(),
        vec![FixtureTensor {
            name: "w.bf16".to_string(),
            shape: vec![2, 2],
            dtype: safetensors::Dtype::BF16,
            bytes: bf16_bytes(&values),
        }],
    );
    let arr = get_tensor_f32(&shards, &index, "w.bf16").unwrap().unwrap();
    assert_eq!(arr.shape(), &[2, 2]);
    for (got, want) in arr.as_slice().unwrap().iter().zip(values.iter()) {
        assert!(
            (got - want).abs() < 0.05,
            "{got} != {want} (bf16 rt has 7-bit mantissa)"
        );
    }
}

#[test]
fn get_tensor_f32_refuses_a_non_2d_tensor() {
    // The gate-vector path expects [num_features, hidden] matrices; a 1D
    // tensor under such a key is a layout this extractor does not know.
    let dir = tempfile::tempdir().unwrap();
    let (shards, index) = write_fixture(
        dir.path(),
        vec![FixtureTensor {
            name: "v".to_string(),
            shape: vec![4],
            dtype: safetensors::Dtype::F32,
            bytes: f32_bytes(&[1.0, 2.0, 3.0, 4.0]),
        }],
    );
    assert_refused(get_tensor_f32(&shards, &index, "v"));
}

#[test]
fn get_tensor_f32_refuses_a_non_float_dtype() {
    // I64 has no decoder here and no I8+F8_E8M0 companion to trigger the
    // MXFP4 path, so it is refused by name.
    let dir = tempfile::tempdir().unwrap();
    let bytes: Vec<u8> = (0..32).collect(); // 4 i64 values
    let (shards, index) = write_fixture(
        dir.path(),
        vec![FixtureTensor {
            name: "ids".to_string(),
            shape: vec![2, 2],
            dtype: safetensors::Dtype::I64,
            bytes,
        }],
    );
    assert_refused(get_tensor_f32(&shards, &index, "ids"));
}

#[test]
fn get_tensor_f32_refuses_i8_without_a_scale_companion() {
    // I8 .weight without an I8+F8_E8M0 companion must fall through to
    // the dtype match — and I8 isn't in {F32,F16,BF16}, so it is refused.
    let dir = tempfile::tempdir().unwrap();
    let (shards, index) = write_fixture(
        dir.path(),
        vec![FixtureTensor {
            name: "experts.0.w1.weight".to_string(),
            shape: vec![2, 16],
            dtype: safetensors::Dtype::I8,
            bytes: vec![0u8; 32],
        }],
    );
    assert_refused(get_tensor_f32(&shards, &index, "experts.0.w1.weight"));
}

#[test]
fn get_tensor_f32_refuses_i8_with_the_wrong_scale_dtype() {
    // The companion `.scale` exists but is BF16 instead of F8_E8M0 —
    // the MXFP4 detector requires F8_E8M0 specifically. The detector
    // should bail and the dtype refusal fires.
    let dir = tempfile::tempdir().unwrap();
    let (shards, index) = write_fixture(
        dir.path(),
        vec![
            FixtureTensor {
                name: "experts.0.w1.weight".to_string(),
                shape: vec![2, 16],
                dtype: safetensors::Dtype::I8,
                bytes: vec![0u8; 32],
            },
            FixtureTensor {
                name: "experts.0.w1.scale".to_string(),
                shape: vec![2, 1],
                dtype: safetensors::Dtype::BF16,
                bytes: bf16_bytes(&[1.0, 1.0]),
            },
        ],
    );
    assert_refused(get_tensor_f32(&shards, &index, "experts.0.w1.weight"));
}

#[test]
fn get_tensor_f32_refuses_i8_with_a_bad_scale_shape() {
    // Scale row count must match weight row count. Mismatch → bail.
    let dir = tempfile::tempdir().unwrap();
    let (shards, index) = write_fixture(
        dir.path(),
        vec![
            FixtureTensor {
                name: "experts.0.w1.weight".to_string(),
                shape: vec![2, 16],
                dtype: safetensors::Dtype::I8,
                bytes: vec![0u8; 32],
            },
            FixtureTensor {
                name: "experts.0.w1.scale".to_string(),
                shape: vec![3, 1], // rows=3, weight has rows=2 → mismatch
                dtype: safetensors::Dtype::F8_E8M0,
                bytes: vec![127u8; 3], // 2^0 = 1.0
            },
        ],
    );
    assert_refused(get_tensor_f32(&shards, &index, "experts.0.w1.weight"));
}

#[test]
fn get_tensor_f32_refuses_i8_with_an_unsupported_group_size() {
    // group_size = cols_unpacked / s_shape[1]. Allowed: {16, 32, 64,
    // 128}. weight cols=16 → cols_unpacked=32. With s_shape[1]=4 →
    // group_size=8 → not supported → bail.
    let dir = tempfile::tempdir().unwrap();
    let (shards, index) = write_fixture(
        dir.path(),
        vec![
            FixtureTensor {
                name: "experts.0.w1.weight".to_string(),
                shape: vec![2, 16],
                dtype: safetensors::Dtype::I8,
                bytes: vec![0u8; 32],
            },
            FixtureTensor {
                name: "experts.0.w1.scale".to_string(),
                shape: vec![2, 4], // groups=4 → group_size=8, not in {16,32,64,128}
                dtype: safetensors::Dtype::F8_E8M0,
                bytes: vec![127u8; 8],
            },
        ],
    );
    assert_refused(get_tensor_f32(&shards, &index, "experts.0.w1.weight"));
}

#[test]
fn get_tensor_f32_i8_mxfp4_dequantizes_when_companion_matches() {
    // The full MXFP4 happy path. MXFP4 packs 2 FP4 nibbles per byte,
    // 32-element blocks → each (row, block) consumes 16 bytes of
    // weight + 1 byte of F8_E8M0 scale.
    //
    // Layout: weight [rows=2, packed_cols=32] (=2 blocks of 16 bytes
    // each per row), scale [rows=2, groups=2]. cols_unpacked = 64,
    // group_size = 64 / 2 = 32 ✓ (in the allowed set).
    //
    // All nibbles zero + scale=1.0 (F8_E8M0 byte=127) → all output
    // zero (FP4 lookup of 0 is 0.0).
    let dir = tempfile::tempdir().unwrap();
    let weight_bytes = vec![0u8; 2 * 32]; // 64 bytes
    let scale_bytes = vec![127u8; 2 * 2]; // 4 bytes, 2^0 = 1.0
    let (shards, index) = write_fixture(
        dir.path(),
        vec![
            FixtureTensor {
                name: "experts.0.w1.weight".to_string(),
                shape: vec![2, 32],
                dtype: safetensors::Dtype::I8,
                bytes: weight_bytes,
            },
            FixtureTensor {
                name: "experts.0.w1.scale".to_string(),
                shape: vec![2, 2],
                dtype: safetensors::Dtype::F8_E8M0,
                bytes: scale_bytes,
            },
        ],
    );
    let arr = get_tensor_f32(&shards, &index, "experts.0.w1.weight")
        .unwrap()
        .unwrap();
    // Output shape: [rows=2, cols_unpacked = 32 * 2 = 64].
    assert_eq!(arr.shape(), &[2, 64]);
    for v in arr.iter() {
        assert_eq!(*v, 0.0);
    }
}

/// The tensor is there, so the answer must not be "absent".
#[track_caller]
fn assert_refused(result: Result<Option<Array2<f32>>, VindexError>) {
    let err = result.expect_err("a present but unreadable tensor must be an error");
    assert!(
        matches!(
            err,
            VindexError::Parse(_) | VindexError::UnsupportedDtype(_)
        ),
        "{err}"
    );
}

#[test]
fn a_vector_reads_as_a_vector_and_a_matrix_does_not() {
    let dir = tempfile::tempdir().unwrap();
    let values = [1.0f32, 2.0, 3.0, 4.0];
    let tensor = |name: &str, shape: Vec<usize>| FixtureTensor {
        name: name.to_string(),
        shape,
        dtype: safetensors::Dtype::F32,
        bytes: f32_bytes(&values),
    };
    let (shards, index) = write_fixture(
        dir.path(),
        vec![tensor("b.bias", vec![4]), tensor("m.weight", vec![2, 2])],
    );
    let source = TensorSource::Safetensors { shards, index };
    assert_eq!(source.get_vector_f32("b.bias").unwrap().unwrap(), values);
    assert!(source.get_vector_f32("absent").unwrap().is_none());
    assert!(source.get_vector_f32("m.weight").is_err());
    assert!(source.contains("b.bias") && !source.contains("absent"));
    assert_eq!(source.require_raw("m.weight").unwrap().shape(), [2, 2]);
    for missing in [
        source.require_raw("absent").map(|_| ()),
        source.require_tensor_f32("absent").map(|_| ()),
    ] {
        assert!(matches!(missing, Err(VindexError::MissingTensor(k)) if k == "absent"));
    }
}

// ── normalize_key (existing tests; left untouched) ───────────────────

#[test]
fn normalize_strips_first_matching_prefix() {
    let prefixes = ["model.", "transformer."];
    assert_eq!(
        normalize_key("model.layers.0.mlp.gate_proj.weight", &prefixes),
        "layers.0.mlp.gate_proj.weight",
    );
}

#[test]
fn normalize_keeps_key_when_no_prefix_matches() {
    let prefixes = ["model.", "transformer."];
    assert_eq!(
        normalize_key("layers.0.mlp.gate_proj.weight", &prefixes),
        "layers.0.mlp.gate_proj.weight",
    );
}

#[test]
fn normalize_uses_first_match_only() {
    // First matching prefix wins; the second isn't applied to the
    // residue. Pinning this matters because the safetensors loader
    // walks tensors with a fixed prefix list — re-stripping would
    // mangle keys like "model.model.embed_tokens.weight".
    let prefixes = ["model.", "model.model."];
    assert_eq!(
        normalize_key("model.model.embed_tokens.weight", &prefixes),
        "model.embed_tokens.weight",
    );
}

#[test]
fn normalize_with_empty_prefix_list_is_identity() {
    assert_eq!(normalize_key("anything", &[]), "anything");
}

#[test]
fn normalize_handles_empty_input() {
    let prefixes = ["model."];
    assert_eq!(normalize_key("", &prefixes), "");
}

/// A GGUF v3 file of f32 tensors, each `(name, dims, offset)` into a data
/// section of `data`.
fn gguf_source(
    dir: &std::path::Path,
    tensors: &[(&str, &[u64], u64)],
    data: &[f32],
) -> TensorSource {
    const VERSION: u32 = 3;
    const ALIGNMENT: usize = 32;
    const TYPE_F32: u32 = 0;
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(VERSION.to_le_bytes());
    bytes.extend((tensors.len() as u64).to_le_bytes());
    bytes.extend(0u64.to_le_bytes()); // no metadata
    for (name, dims, offset) in tensors {
        bytes.extend((name.len() as u64).to_le_bytes());
        bytes.extend(name.as_bytes());
        bytes.extend((dims.len() as u32).to_le_bytes());
        for dim in *dims {
            bytes.extend(dim.to_le_bytes());
        }
        bytes.extend(TYPE_F32.to_le_bytes());
        bytes.extend(offset.to_le_bytes());
    }
    bytes.resize(bytes.len().next_multiple_of(ALIGNMENT), 0);
    bytes.extend(f32_bytes(data));
    let path = dir.join("model.gguf");
    std::fs::write(&path, bytes).unwrap();
    let gguf = larql_models::loading::gguf::GgufFile::open(&path).unwrap();
    TensorSource::Gguf(GgufTensorSource::from_gguf(gguf, 3, 2).unwrap())
}

#[test]
fn a_gguf_source_reads_each_rank_as_itself_and_refuses_the_other() {
    let dir = tempfile::tempdir().unwrap();
    let source = gguf_source(
        dir.path(),
        &[("bias", &[2], 0), ("matrix", &[2, 1], 0)],
        &[1.5, -2.0],
    );
    assert_eq!(
        source.get_vector_f32("bias").unwrap(),
        Some(vec![1.5, -2.0])
    );
    assert_eq!(source.require_tensor_f32("matrix").unwrap().dim(), (1, 2));
    assert!(source.get_vector_f32("matrix").is_err());
    assert_refused(source.get_tensor_f32("bias"));
    assert!(source.get_vector_f32("absent").unwrap().is_none());
    // GGUF has no packed MXFP4 pair to lend, whatever the key.
    for err in [
        source.require_raw("matrix").err().unwrap(),
        source.require_tensor_f32("absent").unwrap_err(),
    ] {
        assert!(matches!(err, VindexError::MissingTensor(_)), "{err}");
    }
}
