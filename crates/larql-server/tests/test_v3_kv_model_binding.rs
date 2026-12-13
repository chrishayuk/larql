//! Retained K/V state resumes only over the weights that wrote it.
//!
//! A model id does not name weights: unload a model, load another container
//! of the same name, and the id is back with different numbers behind it.
//! Unloading clears the retained states, but a response that finishes after
//! that point still saves its own. The state itself has to know its model.

use std::path::{Path, PathBuf};

use larql_inference::test_utils::synthetic_tokenizer_json;
use larql_inference::{EosConfig, SamplingConfig};
use larql_server::bootstrap::{load_artifact, LoadVindexOptions, LoadedArtifact};
use larql_server::vindex3::{generate_v3_resumable, V3Generation, V3KvHandoff, V3Model};
use larql_vindex::format::vindex3::fixtures::{
    dense_f32_model, encode_fixture_container, miniature_glimmer, G_VOCAB,
};

const MODEL_NAME: &str = "same-name";
const PROMPT: [u32; 3] = [1, 2, 3];
const NEXT_TURN: [u32; 2] = [6, 7];
const NEW_TOKENS: usize = 4;
const SAFETENSORS_LEN_BYTES: usize = 8;

/// The fixture with its token embeddings moved along by one row: the same
/// geometry and the same name over different weights.
fn glimmer_with_other_embeddings(dir: &Path) {
    miniature_glimmer(dir);
    let path = std::fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .find(|path| path.extension().is_some_and(|e| e == "safetensors"))
        .expect("the fixture writes one safetensors file");
    let mut bytes = std::fs::read(&path).unwrap();
    let (len, rest) = bytes.split_at(SAFETENSORS_LEN_BYTES);
    let header_len = u64::from_le_bytes(len.try_into().unwrap()) as usize;
    let header: serde_json::Value = serde_json::from_slice(&rest[..header_len]).unwrap();
    let embedding = header
        .as_object()
        .unwrap()
        .iter()
        .find_map(|(name, tensor)| name.contains("embed_tokens").then_some(tensor))
        .expect("the fixture has token embeddings");
    let offset = |i: usize| embedding["data_offsets"][i].as_u64().unwrap() as usize;
    let data = SAFETENSORS_LEN_BYTES + header_len;
    let table = &mut bytes[data + offset(0)..data + offset(1)];
    table.rotate_left(table.len() / G_VOCAB);
    std::fs::write(&path, bytes).unwrap();
}

fn container(root: &Path, write: fn(&Path)) -> PathBuf {
    let (checkpoint, container) = (root.join("checkpoint"), root.join(MODEL_NAME));
    std::fs::create_dir_all(&checkpoint).unwrap();
    std::fs::create_dir_all(&container).unwrap();
    encode_fixture_container(write, &checkpoint, &container, MODEL_NAME);
    std::fs::write(
        container.join("tokenizer.json"),
        synthetic_tokenizer_json(G_VOCAB),
    )
    .unwrap();
    container
}

fn bind(container: &Path) -> V3Model {
    match load_artifact(&container.to_string_lossy(), LoadVindexOptions::default()).unwrap() {
        LoadedArtifact::V3(model) => *model,
        LoadedArtifact::V2(_) => panic!("must bind as V3"),
    }
}

fn generate(
    model: &V3Model,
    prompt: &[u32],
    resume: Option<V3KvHandoff>,
) -> (V3Generation, V3KvHandoff) {
    let (sampling, eos) = (SamplingConfig::default(), EosConfig::default());
    generate_v3_resumable(model, prompt, resume, NEW_TOKENS, sampling, &eos, |_, _| {}).unwrap()
}

/// What a later turn sends: everything the state absorbed, and more.
fn next_turn(state: &V3KvHandoff) -> Vec<u32> {
    [state.absorbed_ids.as_slice(), &NEXT_TURN].concat()
}

fn assert_refused(model: &V3Model, state: V3KvHandoff) {
    let prompt = next_turn(&state);
    let (recovered, kept) = generate(model, &prompt, Some(state));
    assert_eq!(recovered.reused_prompt_tokens, 0);
    let refusal = recovered.continuation_refused.expect("must say so");
    assert_eq!(refusal.kind(), "model_changed");
    assert_eq!(recovered.ids, generate(model, &prompt, None).0.ids);

    // The recovered turn's own state belongs to this model.
    let prompt = next_turn(&kept);
    let (resumed, _) = generate(model, &prompt, Some(kept));
    assert_eq!(resumed.continuation_refused, None);
    assert!(resumed.reused_prompt_tokens > 0);
}

#[test]
fn state_from_other_weights_under_the_same_id_is_refused() {
    let (old_root, new_root) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let old = bind(&container(old_root.path(), miniature_glimmer));
    let new = bind(&container(new_root.path(), glimmer_with_other_embeddings));
    assert_eq!(old.id, new.id, "the id does not tell them apart");

    let (_, state) = generate(&old, &PROMPT, None);
    assert_refused(&new, state);
}

/// State of another shape is refused for the same reason, before anything
/// reads its rows.
#[test]
fn state_of_another_geometry_under_the_same_id_is_refused() {
    let (old_root, new_root) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let old = bind(&container(old_root.path(), miniature_glimmer));
    let new = bind(&container(new_root.path(), dense_f32_model));
    assert_eq!(old.id, new.id, "the id does not tell them apart");

    let (_, state) = generate(&old, &PROMPT, None);
    assert_refused(&new, state);
}

/// Nothing proves a second load read the same bytes, so it counts as another
/// model. The cost is one prefill.
#[test]
fn state_from_an_earlier_load_of_the_same_container_is_refused() {
    let root = tempfile::tempdir().unwrap();
    let path = container(root.path(), miniature_glimmer);
    let (_, state) = generate(&bind(&path), &PROMPT, None);
    assert_refused(&bind(&path), state);
}

/// State whose writer is not recorded cannot be shown to belong here.
#[test]
fn state_that_names_no_model_is_refused() {
    let root = tempfile::tempdir().unwrap();
    let model = bind(&container(root.path(), miniature_glimmer));
    let (_, mut state) = generate(&model, &PROMPT, None);
    state.source = None;
    assert_refused(&model, state);
}
