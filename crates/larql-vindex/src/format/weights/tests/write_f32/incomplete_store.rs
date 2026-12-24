//! A vindex whose files do not hold what its manifest names must not load.
//!
//! Each case used to load: the entry was skipped, and the forward pass ran
//! without the tensor, or projected through the embeddings.

use super::*;
use crate::format::filenames::MODEL_WEIGHTS_BIN;
use crate::format::weights::load::{load_model_weights_kquant, load_model_weights_with_opts};
use crate::format::weights::write_kquant::write_model_weights_kquant;
use crate::format::weights::{weight_files_needed, LoadWeightsOptions};
use crate::ExtractLevel;

/// A written store whose model declares its head separate from the
/// embeddings.
fn untied_store() -> tempfile::TempDir {
    let mut arch = qwen2_arch_json();
    arch["tie_word_embeddings"] = serde_json::json!(false);
    let tmp = tempfile::tempdir().unwrap();
    let weights = dense_model_weights(&arch);
    write_vindex_scaffolding(tmp.path(), &weights);
    write_model_weights(&weights, tmp.path(), &mut SilentBuildCallbacks).unwrap();
    tmp
}

fn edit_json(path: &Path, edit: impl FnOnce(&mut serde_json::Value)) {
    let mut json = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    edit(&mut json);
    std::fs::write(path, json.to_string()).unwrap();
}

/// What `larql slice` records when it leaves files out.
fn set_level(dir: &Path, level: ExtractLevel) {
    edit_json(&dir.join(INDEX_JSON), |index| {
        index["extract_level"] = serde_json::json!(level.to_string());
    });
}

fn truncate(path: &Path, by: u64) {
    let file = std::fs::OpenOptions::new().write(true).open(path).unwrap();
    let len = file.metadata().unwrap().len();
    file.set_len(len - by).unwrap();
}

fn load_err(dir: &Path) -> String {
    match load_model_weights(dir, &mut SilentLoadCallbacks) {
        Ok(_) => panic!("an incomplete store must not load"),
        Err(e) => e.to_string(),
    }
}

#[test]
fn a_file_cut_short_is_refused_by_name() {
    for name in [NORMS_BIN, ATTN_WEIGHTS_BIN, LM_HEAD_BIN, GATE_VECTORS_BIN] {
        let store = untied_store();
        truncate(&store.path().join(name), 1);
        let err = load_err(store.path());
        assert!(err.contains(name) && err.contains("truncated"), "{err}");
    }
}

#[test]
fn an_emptied_file_and_a_missing_one_are_refused() {
    let store = untied_store();
    std::fs::write(store.path().join(NORMS_BIN), b"").unwrap();
    assert!(load_err(store.path()).contains("is 0 bytes"));

    std::fs::remove_file(store.path().join(NORMS_BIN)).unwrap();
    assert!(load_err(store.path()).contains("norms.bin is missing"));

    std::fs::create_dir(store.path().join(NORMS_BIN)).unwrap();
    assert!(load_err(store.path()).contains(NORMS_BIN));
}

/// A slice omits whole files and records a lower level, and still loads.
#[test]
fn a_slice_loads_without_the_files_its_level_leaves_out() {
    let store = untied_store();
    for name in [UP_WEIGHTS_BIN, DOWN_WEIGHTS_BIN] {
        std::fs::remove_file(store.path().join(name)).unwrap();
    }
    assert!(load_err(store.path()).contains("is missing"));
    set_level(store.path(), ExtractLevel::Attention);
    let loaded = load_model_weights(store.path(), &mut SilentLoadCallbacks).unwrap();
    assert!(loaded.tensors.contains_key(&loaded.arch.attn_q_key(0)));
    assert!(!loaded.tensors.contains_key(&loaded.arch.ffn_up_key(0)));
}

#[test]
fn a_lost_untied_head_is_never_replaced_by_the_embeddings() {
    let store = untied_store();
    std::fs::remove_file(store.path().join(LM_HEAD_BIN)).unwrap();
    assert!(load_err(store.path()).contains("lm_head.bin is missing"));

    // A slice that still runs attention samples tokens, so it needs one.
    set_level(store.path(), ExtractLevel::Inference);
    assert!(load_err(store.path()).contains("tie_word_embeddings: false"));

    // A caller that computes no logits says so, or keeps no attention.
    let opts = LoadWeightsOptions {
        skip_lm_head: true,
        ..Default::default()
    };
    let skipped =
        load_model_weights_with_opts(store.path(), &mut SilentLoadCallbacks, opts).unwrap();
    assert!(skipped.lm_head.is_empty());
    set_level(store.path(), ExtractLevel::Browse);
    let server = load_model_weights(store.path(), &mut SilentLoadCallbacks).unwrap();
    assert!(server.lm_head.is_empty());
}

#[test]
fn a_tied_head_is_the_embeddings() {
    let store = untied_store();
    std::fs::remove_file(store.path().join(LM_HEAD_BIN)).unwrap();
    set_level(store.path(), ExtractLevel::Inference);
    edit_json(&store.path().join(INDEX_JSON), |index| {
        index["model_config"]["tie_word_embeddings"] = serde_json::json!(true);
    });
    let loaded = load_model_weights(store.path(), &mut SilentLoadCallbacks).unwrap();
    assert_eq!(loaded.lm_head, loaded.embed);
}

/// The byte count decides the float width, so a shape it does not fit is
/// not something to guess at. A matrix with one axis used to panic.
#[test]
fn an_entry_whose_shape_does_not_fit_is_refused_not_guessed() {
    let cases: [(&str, serde_json::Value, &str); 4] = [
        ("tensor", serde_json::json!([3]), "neither f32 nor f16"),
        (
            "tensor",
            serde_json::json!([NUM_Q_HEADS * HEAD_DIM * HIDDEN]),
            "declares shape",
        ),
        ("vector", serde_json::json!([HIDDEN + 1]), "neither f32"),
        (
            "tensor",
            serde_json::json!([usize::MAX, usize::MAX]),
            "neither f32",
        ),
    ];
    for (kind, shape, why) in cases {
        let store = untied_store();
        edit_json(&store.path().join(WEIGHT_MANIFEST_JSON), |manifest| {
            let entries = manifest.as_array_mut().unwrap();
            let entry = entries.iter_mut().find(|e| e["kind"] == kind).unwrap();
            entry["shape"] = shape.clone();
        });
        let err = load_err(store.path());
        assert!(err.contains(why), "{kind} {shape}: {err}");
    }
}

#[test]
fn an_extent_past_any_file_is_refused_not_wrapped() {
    let store = untied_store();
    edit_json(&store.path().join(WEIGHT_MANIFEST_JSON), |manifest| {
        manifest[0]["offset"] = serde_json::json!(u64::MAX);
    });
    assert!(load_err(store.path()).contains("too short"));
}

// ── the k-quant loader ───────────────────────────────────────────────

fn untied_kquant_store() -> (tempfile::TempDir, ModelWeights) {
    let mut arch = qwen2_arch_json();
    arch["tie_word_embeddings"] = serde_json::json!(false);
    let tmp = tempfile::tempdir().unwrap();
    let weights = dense_model_weights(&arch);
    write_vindex_scaffolding(tmp.path(), &weights);
    // The k-quant writer needs every projection it quantises.
    let mut weights = weights;
    for layer in 0..NUM_LAYERS {
        let key = weights.arch.ffn_gate_key(layer);
        weights
            .tensors
            .insert(key, fill(INTERMEDIATE, HIDDEN, 7.0).into_shared());
    }
    write_model_weights_kquant(&weights, tmp.path(), &mut SilentBuildCallbacks).unwrap();
    (tmp, weights)
}

fn load_kquant_err(dir: &Path) -> String {
    match load_model_weights_kquant(dir, &mut SilentLoadCallbacks) {
        Ok(_) => panic!("an incomplete store must not load"),
        Err(e) => e.to_string(),
    }
}

/// `HIDDEN` is far from a whole k-quant block, so every row after the
/// first is read from the wrong place unless the padding is stripped.
#[test]
fn the_kquant_head_reads_back_row_by_row() {
    let (store, weights) = untied_kquant_store();
    let loaded = load_model_weights_kquant(store.path(), &mut SilentLoadCallbacks).unwrap();
    assert_eq!(loaded.lm_head.shape(), weights.lm_head.shape());
    // A misread row holds the padding's zeros, nowhere near the values.
    for (got, want) in loaded.lm_head.iter().zip(weights.lm_head.iter()) {
        assert!((got - want).abs() < want.abs() * 0.05, "{got} vs {want}");
    }
}

/// Some checkpoints pad the head past the vocabulary they declare.
#[test]
fn a_kquant_head_padded_past_the_vocabulary_keeps_only_the_tokens() {
    let (store, _) = untied_kquant_store();
    let exact = load_model_weights_kquant(store.path(), &mut SilentLoadCallbacks).unwrap();
    let path = store
        .path()
        .join(crate::format::filenames::LM_HEAD_KQUANT_BIN);
    let mut head = std::fs::read(&path).unwrap();
    let one_row = head.len() / VOCAB;
    head.extend(vec![0xffu8; one_row]);
    std::fs::write(&path, head).unwrap();
    let padded = load_model_weights_kquant(store.path(), &mut SilentLoadCallbacks).unwrap();
    assert_eq!(padded.lm_head, exact.lm_head);
}

#[test]
fn the_kquant_loader_refuses_a_cut_file_and_a_lost_head() {
    let (store, _) = untied_kquant_store();
    truncate(&store.path().join(NORMS_BIN), 1);
    assert!(load_kquant_err(store.path()).contains(NORMS_BIN));

    let (store, _) = untied_kquant_store();
    let head = store
        .path()
        .join(crate::format::filenames::LM_HEAD_KQUANT_BIN);
    truncate(&head, 1);
    assert!(load_kquant_err(store.path()).contains("lm_head"));
    std::fs::remove_file(&head).unwrap();
    set_level(store.path(), ExtractLevel::Attention);
    assert!(load_kquant_err(store.path()).contains("tie_word_embeddings: false"));
}

/// Skipping a layer store that does not parse ran the layer without its
/// experts.
#[test]
fn a_per_layer_store_that_does_not_parse_is_refused_by_name() {
    for (bytes, why) in [
        (&b""[..], "is empty"),
        (b"not a layer store", "not a readable"),
    ] {
        let (store, _) = untied_kquant_store();
        edit_json(&store.path().join(INDEX_JSON), |index| {
            index["ffn_layout"] = serde_json::json!("per_layer");
        });
        let path = store
            .path()
            .join(crate::format::filenames::layer_weights_filename(0));
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, bytes).unwrap();
        let err = load_kquant_err(store.path());
        assert!(err.contains("layer_00") && err.contains(why), "{err}");
    }
}

/// Attention ends in a projection, so extracting at that level writes the
/// head the embeddings cannot stand in for.
#[test]
fn an_attention_level_store_of_an_untied_model_keeps_its_head_and_loads() {
    let mut arch = qwen2_arch_json();
    arch["tie_word_embeddings"] = serde_json::json!(false);
    let weights = dense_model_weights(&arch);
    let tmp = tempfile::tempdir().unwrap();
    write_vindex_scaffolding(tmp.path(), &weights);
    let opts = WriteWeightsOptions {
        level: ExtractLevel::Attention,
        ..Default::default()
    };
    write_model_weights_with_opts(&weights, tmp.path(), &mut SilentBuildCallbacks, opts).unwrap();
    set_level(tmp.path(), ExtractLevel::Attention);
    let loaded = load_model_weights(tmp.path(), &mut SilentLoadCallbacks).unwrap();
    assert_eq!(loaded.lm_head, weights.lm_head);
}

/// The answer `larql slice` acts on is the loaders' own rule.
#[test]
fn the_files_a_level_needs_are_the_ones_the_loader_refuses_without() {
    let store = untied_store();
    let needed = |level| weight_files_needed(store.path(), level).unwrap();
    let always = [NORMS_BIN, WEIGHT_MANIFEST_JSON];
    assert!(needed(ExtractLevel::Browse).iter().eq(always));
    for (level, present, absent) in [
        (ExtractLevel::Attention, ATTN_WEIGHTS_BIN, UP_WEIGHTS_BIN),
        (ExtractLevel::Inference, UP_WEIGHTS_BIN, GATE_VECTORS_BIN),
        (ExtractLevel::All, DOWN_WEIGHTS_BIN, EMBEDDINGS_BIN),
    ] {
        let files = needed(level);
        for name in always.into_iter().chain([LM_HEAD_BIN, present]) {
            assert!(files.contains(name), "{level}: {name}");
        }
        assert!(!files.contains(absent), "{level}: {absent}");
    }
}

#[test]
fn asking_what_a_level_needs_refuses_a_store_that_cannot_say() {
    let store = untied_store();
    // From before the weights were split into one file per component.
    edit_json(&store.path().join(WEIGHT_MANIFEST_JSON), |manifest| {
        for entry in manifest.as_array_mut().unwrap() {
            entry["file"] = serde_json::json!("");
        }
    });
    let ask = || weight_files_needed(store.path(), ExtractLevel::Attention);
    assert!(ask().unwrap().contains(MODEL_WEIGHTS_BIN));

    std::fs::remove_file(store.path().join(WEIGHT_MANIFEST_JSON)).unwrap();
    let err = ask().unwrap_err().to_string();
    assert!(err.contains(WEIGHT_MANIFEST_JSON), "{err}");
    edit_json(&store.path().join(INDEX_JSON), |index| {
        index["model_config"] = serde_json::Value::Null;
    });
    let err = ask().unwrap_err().to_string();
    assert!(err.contains("model_config"), "{err}");
}
