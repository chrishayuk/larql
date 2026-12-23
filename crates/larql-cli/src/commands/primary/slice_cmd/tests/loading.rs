//! A slice is loaded back: the parts it writes satisfy the level it declares.

use std::path::{Path, PathBuf};

use larql_vindex::{
    load_model_weights_kquant, load_model_weights_with_opts, ExtractLevel, LoadWeightsOptions,
    QuantFormat, SilentLoadCallbacks,
};

use super::*;

const HIDDEN: usize = 8;
const INTERMEDIATE: usize = 16;
const VOCAB: usize = 12;
const LAYERS: usize = 2;
/// Width of the per-layer embeddings, in the model that has them.
const PER_LAYER: usize = 4;
const DOWN_TOP_K: usize = 2;

/// A one-shard checkpoint of `tensors`, each filled with distinct values.
fn write_checkpoint(dir: &Path, config: &serde_json::Value, tensors: &[(String, Vec<usize>)]) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    let mut header = serde_json::Map::new();
    let mut payload: Vec<u8> = Vec::new();
    for (name, shape) in tensors {
        let start = payload.len();
        let count: usize = shape.iter().product();
        payload.extend((0..count).flat_map(|i| (1.0 + i as f32 * 0.01).to_le_bytes()));
        header.insert(
            name.clone(),
            serde_json::json!({
                "dtype": "F32", "shape": shape, "data_offsets": [start, payload.len()]
            }),
        );
    }
    let header = serde_json::Value::Object(header).to_string();
    let mut shard = (header.len() as u64).to_le_bytes().to_vec();
    shard.extend(header.as_bytes());
    shard.extend(payload);
    std::fs::write(dir.join("model.safetensors"), shard).unwrap();
}

/// The tensors of a small decoder whose names start with `prefix`.
fn decoder_tensors(prefix: &str) -> Vec<(String, Vec<usize>)> {
    let mut tensors = vec![
        (format!("{prefix}embed_tokens.weight"), vec![VOCAB, HIDDEN]),
        (format!("{prefix}norm.weight"), vec![HIDDEN]),
    ];
    for layer in 0..LAYERS {
        let square = ["q_proj", "k_proj", "v_proj", "o_proj"]
            .map(|p| (format!("self_attn.{p}"), vec![HIDDEN, HIDDEN]));
        let rest = [
            ("mlp.gate_proj", vec![INTERMEDIATE, HIDDEN]),
            ("mlp.up_proj", vec![INTERMEDIATE, HIDDEN]),
            ("mlp.down_proj", vec![HIDDEN, INTERMEDIATE]),
            ("input_layernorm", vec![HIDDEN]),
            ("post_attention_layernorm", vec![HIDDEN]),
        ]
        .map(|(name, shape)| (name.to_string(), shape));
        for (name, shape) in square.into_iter().chain(rest) {
            tensors.push((format!("{prefix}layers.{layer}.{name}.weight"), shape));
        }
    }
    tensors
}

fn geometry(model_type: &str) -> serde_json::Value {
    serde_json::json!({
        "model_type": model_type,
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "head_dim": HIDDEN,
        "vocab_size": VOCAB,
    })
}

/// A model whose output head is its own matrix.
fn untied_model(dir: &Path) {
    let mut config = geometry("llama");
    config["tie_word_embeddings"] = serde_json::json!(false);
    let mut tensors = decoder_tensors("model.");
    tensors.push(("lm_head.weight".into(), vec![VOCAB, HIDDEN]));
    write_checkpoint(dir, &config, &tensors);
}

/// A model that reads a second embedding in every layer.
fn per_layer_model(dir: &Path) {
    let mut text = geometry("gemma4_text");
    text["hidden_size_per_layer_input"] = serde_json::json!(PER_LAYER);
    let prefix = "model.language_model.";
    let mut tensors = decoder_tensors(prefix);
    let all_layers = PER_LAYER * LAYERS;
    for (name, shape) in [
        (
            "per_layer_model_projection.weight",
            vec![all_layers, HIDDEN],
        ),
        ("embed_tokens_per_layer.weight", vec![VOCAB, all_layers]),
        ("per_layer_projection_norm.weight", vec![PER_LAYER]),
    ] {
        tensors.push((format!("{prefix}{name}"), shape));
    }
    for layer in 0..LAYERS {
        for (name, shape) in [
            ("layer_scalar", vec![1]),
            ("per_layer_input_gate.weight", vec![PER_LAYER, HIDDEN]),
            ("per_layer_projection.weight", vec![HIDDEN, PER_LAYER]),
            ("post_per_layer_input_norm.weight", vec![HIDDEN]),
        ] {
            tensors.push((format!("{prefix}layers.{layer}.{name}"), shape));
        }
    }
    let config = serde_json::json!({"model_type": "gemma4", "text_config": text});
    write_checkpoint(dir, &config, &tensors);
}

struct Source {
    _dir: tempfile::TempDir,
    root: PathBuf,
    quant: QuantFormat,
}

impl Source {
    fn extract(model: fn(&Path), level: ExtractLevel, quant: QuantFormat) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let checkpoint = dir.path().join("checkpoint");
        model(&checkpoint);
        let tokenizer = larql_vindex::tokenizers::Tokenizer::from_bytes(
            br#"{"version":"1.0","model":{"type":"BPE","vocab":{},"merges":[]},"added_tokens":[]}"#,
        )
        .unwrap();
        let root = dir.path().join("full");
        larql_vindex::build_vindex_streaming(
            &checkpoint,
            &tokenizer,
            "test/slice",
            &root,
            DOWN_TOP_K,
            0,
            level,
            larql_vindex::StorageDtype::F32,
            quant,
            larql_vindex::WriteWeightsOptions::default(),
            larql_vindex::KquantWriteOptions::default(),
            false,
            larql_vindex::ExtractionRequest::Legacy,
            None,
            &mut larql_vindex::SilentBuildCallbacks,
        )
        .unwrap();
        Self {
            _dir: dir,
            root,
            quant,
        }
    }

    fn slice(&self, parts: BTreeSet<Part>) -> Result<SliceOutcome, String> {
        let out = self._dir.path().join("slice");
        slice_vindex(&self.root, &out, parts, true, false).map_err(|e| e.to_string())
    }

    fn preset(&self, name: &str) -> SliceOutcome {
        self.slice(preset_parts(name).unwrap()).unwrap()
    }

    /// Load a slice as the command it is made for loads it.
    fn load(&self, slice: &SliceOutcome) -> larql_models::ModelWeights {
        let dir = &slice.destination;
        if self.quant == QuantFormat::Q4K {
            return load_model_weights_kquant(dir, &mut SilentLoadCallbacks).unwrap();
        }
        let opts = LoadWeightsOptions {
            skip_ffn: !slice.parts.contains(&Part::Gate),
            skip_embed: !slice.parts.contains(&Part::Embed),
            ..Default::default()
        };
        load_model_weights_with_opts(dir, &mut SilentLoadCallbacks, opts).unwrap()
    }
}

const QUANTS: [QuantFormat; 2] = [QuantFormat::None, QuantFormat::Q4K];

#[test]
fn a_client_slice_of_an_untied_model_carries_its_head_and_loads() {
    for quant in QUANTS {
        let source = Source::extract(untied_model, ExtractLevel::All, quant);
        let client = source.preset("client");
        assert_eq!(client.new_level, ExtractLevel::Attention);
        assert_eq!(client.implied, [Part::LmHead], "{quant}");
        let loaded = source.load(&client);
        assert_eq!(loaded.lm_head.shape(), [VOCAB, HIDDEN]);
    }
}

#[test]
fn a_client_slice_of_a_per_layer_embedding_model_carries_them_and_loads() {
    for quant in QUANTS {
        let source = Source::extract(per_layer_model, ExtractLevel::All, quant);
        let client = source.preset("client");
        assert_eq!(client.new_level, ExtractLevel::Attention);
        assert_eq!(client.implied, [Part::PerLayerEmbed], "{quant}");
        let loaded = source.load(&client);
        let key = loaded.arch.per_layer_embed_key().unwrap();
        assert_eq!(loaded.tensors[&key].shape(), [VOCAB, PER_LAYER * LAYERS]);
    }
}

/// The embeddings are the embed server's; everything else the level needs
/// is here.
#[test]
fn an_attention_slice_loads_without_the_embeddings_it_delegates() {
    for model in [untied_model, per_layer_model] {
        let source = Source::extract(model, ExtractLevel::All, QuantFormat::None);
        let attention = source.preset("attn");
        assert_eq!(attention.implied.len(), 1);
        source.load(&attention);
    }
}

#[test]
fn a_server_slice_loads_and_runs_no_attention_to_need_a_head() {
    for quant in QUANTS {
        for model in [untied_model, per_layer_model] {
            let source = Source::extract(model, ExtractLevel::All, quant);
            let server = source.preset("server");
            assert_eq!(server.new_level, ExtractLevel::Browse);
            assert!(!server.implied.contains(&Part::LmHead));
            source.load(&server);
        }
    }
}

#[test]
fn a_slice_with_attention_and_ffn_loads_at_the_inference_level() {
    let parts = "embed,norms,attn,gate,ffn,manifest";
    for quant in QUANTS {
        for model in [untied_model, per_layer_model] {
            let source = Source::extract(model, ExtractLevel::All, quant);
            let slice = source
                .slice(parts.split(',').map(|p| Part::parse(p).unwrap()).collect())
                .unwrap();
            assert_eq!(slice.new_level, ExtractLevel::Inference);
            source.load(&slice);
        }
    }
}

/// `all` left the per-layer embeddings behind.
#[test]
fn the_all_preset_copies_every_file() {
    let source = Source::extract(per_layer_model, ExtractLevel::All, QuantFormat::None);
    let all = source.preset("all");
    assert!(all.implied.is_empty());
    assert_eq!(all.skipped, Vec::<String>::new());
    source.load(&all);
}

/// Extraction at the attention level writes the head too, so the slice of
/// it has one to copy.
#[test]
fn an_attention_level_extraction_slices_and_loads() {
    for model in [untied_model, per_layer_model] {
        let source = Source::extract(model, ExtractLevel::Attention, QuantFormat::None);
        source.load(&source.preset("client"));
    }
}

#[test]
fn a_part_the_level_needs_is_named_and_nothing_is_written() {
    let source = Source::extract(untied_model, ExtractLevel::All, QuantFormat::None);
    for (parts, file, add) in [
        (
            [Part::Embed, Part::Attn, Part::Manifest],
            NORMS_BIN,
            "norms",
        ),
        (
            [Part::Embed, Part::Attn, Part::Norms],
            WEIGHT_MANIFEST_JSON,
            "manifest",
        ),
    ] {
        let err = source.slice(parts.into_iter().collect()).unwrap_err();
        assert!(
            err.contains(file) && err.contains(&format!("add `{add}`")),
            "{err}"
        );
        assert!(!source._dir.path().join("slice").exists());
    }
}

#[test]
fn a_source_that_lost_a_needed_file_is_refused_by_name() {
    let source = Source::extract(untied_model, ExtractLevel::All, QuantFormat::None);
    std::fs::remove_file(source.root.join(LM_HEAD_BIN)).unwrap();
    let err = source.slice(preset_parts("client").unwrap()).unwrap_err();
    assert!(err.contains("has no lm_head.bin"), "{err}");
}

#[test]
fn a_needed_file_no_part_carries_is_refused() {
    let source = Source::extract(untied_model, ExtractLevel::All, QuantFormat::None);
    let manifest = source.root.join(WEIGHT_MANIFEST_JSON);
    let text = std::fs::read_to_string(&manifest).unwrap();
    std::fs::write(&manifest, text.replace(NORMS_BIN, "stray.bin")).unwrap();
    std::fs::rename(source.root.join(NORMS_BIN), source.root.join("stray.bin")).unwrap();
    let err = source.slice(preset_parts("client").unwrap()).unwrap_err();
    assert!(err.contains("stray.bin, which no slice part"), "{err}");
}

#[test]
fn a_source_without_weights_does_not_give_a_slice_that_claims_them() {
    let source = Source::extract(untied_model, ExtractLevel::Browse, QuantFormat::None);
    let client = source.preset("client");
    assert!(!client.new_has_weights);
    assert!(client.implied.is_empty());
}

#[test]
fn the_command_adds_what_the_level_needs() {
    let source = Source::extract(untied_model, ExtractLevel::All, QuantFormat::None);
    let output = source._dir.path().join("cli");
    run(SliceArgs {
        source: source.root.display().to_string(),
        output: output.clone(),
        parts: vec!["ple".into()],
        preset: Some("client".into()),
        force: false,
        dry_run: false,
    })
    .unwrap();
    assert!(output.join(LM_HEAD_BIN).is_file());
}
