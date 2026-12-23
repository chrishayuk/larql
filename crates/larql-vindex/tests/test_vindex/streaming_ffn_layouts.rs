//! FFN layouts without a gate matrix of their own, through the streaming build.
//! It answers for them as the in-memory build does.

use larql_vindex::format::filenames::GATE_VECTORS_BIN;
use std::path::Path;

const HIDDEN: usize = 8;
const FEATURES: usize = 4;
const VOCAB: usize = 16;
const LAYERS: usize = 2;
const EXPERTS: usize = 3;
const TOKENIZER: &str =
    r#"{"version":"1.0","model":{"type":"BPE","vocab":{},"merges":[]},"added_tokens":[]}"#;

/// A tensor under an architecture key: its shape and the ramp it starts at.
type Tensor = (String, Vec<usize>, f32);

/// Bytes of a ramp of `count` floats that starts at `first`.
fn ramp(count: usize, first: f32) -> Vec<u8> {
    (0..count)
        .flat_map(|i| (first + i as f32).to_le_bytes())
        .collect()
}

fn config(model_type: &str, extra: serde_json::Value) -> serde_json::Value {
    let mut config = serde_json::json!({
        "model_type": model_type,
        "hidden_size": HIDDEN,
        "num_hidden_layers": LAYERS,
        "intermediate_size": FEATURES,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "vocab_size": VOCAB,
    });
    let extra = extra.as_object().unwrap().clone();
    config.as_object_mut().unwrap().extend(extra);
    config
}

/// Write a checkpoint holding the embeddings and `tensors`, and extract it.
fn extract(
    root: &Path,
    config: &serde_json::Value,
    mut tensors: Vec<Tensor>,
) -> std::path::PathBuf {
    let (model, out) = (root.join("model"), root.join("out"));
    std::fs::create_dir(&model).unwrap();
    std::fs::write(model.join("config.json"), config.to_string()).unwrap();
    std::fs::write(model.join("tokenizer.json"), TOKENIZER).unwrap();
    let embed = larql_models::detect_from_json(config)
        .embed_key()
        .to_string();
    tensors.push((embed, vec![VOCAB, HIDDEN], 0.5));
    let stored: Vec<_> = tensors
        .into_iter()
        .map(|(key, shape, first)| {
            let bytes = ramp(shape.iter().product(), first);
            (format!("model.{key}"), shape, bytes)
        })
        .collect();
    let views = stored.iter().map(|(name, shape, bytes)| {
        let view =
            safetensors::tensor::TensorView::new(safetensors::Dtype::F32, shape.clone(), bytes);
        (name.clone(), view.unwrap())
    });
    let file = safetensors::tensor::serialize(views, None).unwrap();
    std::fs::write(model.join("model.safetensors"), file).unwrap();

    larql_vindex::build_vindex_streaming(
        &model,
        &larql_vindex::tokenizers::Tokenizer::from_bytes(TOKENIZER.as_bytes()).unwrap(),
        "test/ffn-layout",
        &out,
        3,
        0,
        larql_vindex::ExtractLevel::Browse,
        larql_vindex::StorageDtype::F32,
        larql_vindex::QuantFormat::None,
        larql_vindex::WriteWeightsOptions::default(),
        larql_vindex::KquantWriteOptions::default(),
        false,
        larql_vindex::ExtractionRequest::Legacy,
        None,
        &mut larql_vindex::SilentBuildCallbacks,
    )
    .unwrap();
    out
}

#[test]
fn streaming_extract_indexes_the_up_projection_of_a_standard_ffn() {
    let config = config("starcoder2", serde_json::json!({}));
    let arch = larql_models::detect_from_json(&config);
    let (mut tensors, mut expected) = (Vec::new(), Vec::new());
    for layer in 0..LAYERS {
        let first = 100.0 * (layer + 1) as f32;
        tensors.push((arch.ffn_up_key(layer), vec![FEATURES, HIDDEN], first));
        tensors.push((arch.ffn_down_key(layer), vec![HIDDEN, FEATURES], 1.0));
        expected.extend(ramp(FEATURES * HIDDEN, first));
    }
    let root = tempfile::tempdir().unwrap();
    let out = extract(root.path(), &config, tensors);

    assert_eq!(std::fs::read(out.join(GATE_VECTORS_BIN)).unwrap(), expected);
    let layers = larql_vindex::load_vindex_config(&out).unwrap().layers;
    assert_eq!(layers.len(), LAYERS);
    assert!(layers.iter().all(|layer| layer.num_features == FEATURES));
}

/// Experts stacked in one tensor are present, not missing: the extraction
/// finishes, and the index claims no per-feature rows for them.
#[test]
fn streaming_extract_of_stacked_experts_claims_no_gate_rows() {
    let config = config(
        "granitemoe",
        serde_json::json!({"num_local_experts": EXPERTS, "num_experts_per_tok": 1}),
    );
    let arch = larql_models::detect_from_json(&config);
    let mut tensors = Vec::new();
    for layer in 0..LAYERS {
        let gate_up = arch.packed_experts_gate_up_key(layer).unwrap();
        let down = arch.packed_experts_down_key(layer).unwrap();
        tensors.push((gate_up, vec![EXPERTS, 2 * FEATURES, HIDDEN], 0.0));
        tensors.push((down, vec![EXPERTS, HIDDEN, FEATURES], 0.0));
    }
    let root = tempfile::tempdir().unwrap();
    let out = extract(root.path(), &config, tensors);

    assert!(std::fs::read(out.join(GATE_VECTORS_BIN))
        .unwrap()
        .is_empty());
    let layers = larql_vindex::load_vindex_config(&out).unwrap().layers;
    assert_eq!(
        layers.iter().map(|layer| layer.num_features).sum::<usize>(),
        0
    );
}
