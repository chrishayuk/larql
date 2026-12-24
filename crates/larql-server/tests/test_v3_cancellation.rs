//! A stopped generation stops computing, and what it hands back is usable.

use std::path::Path;

use larql_inference::test_utils::synthetic_tokenizer_json;
use larql_inference::{EosConfig, SamplingConfig};
use larql_server::bootstrap::{load_artifact, LoadVindexOptions, LoadedArtifact};
use larql_server::stop::StopSignal;
use larql_server::vindex3::{generate_v3_request, V3Generation, V3KvHandoff, V3Model};
use larql_vindex::format::vindex3::fixtures::{
    encode_fixture_container, miniature_glimmer, G_VOCAB,
};

const PROMPT: [u32; 3] = [1, 2, 3];
const BUDGET: usize = 12;
const STOP_AFTER: usize = 3;

fn bind(root: &Path) -> V3Model {
    let (checkpoint, container) = (root.join("checkpoint"), root.join("m"));
    std::fs::create_dir_all(&checkpoint).unwrap();
    std::fs::create_dir_all(&container).unwrap();
    encode_fixture_container(miniature_glimmer, &checkpoint, &container, "m");
    std::fs::write(
        container.join("tokenizer.json"),
        synthetic_tokenizer_json(G_VOCAB),
    )
    .unwrap();
    match load_artifact(&container.to_string_lossy(), LoadVindexOptions::default()).unwrap() {
        LoadedArtifact::V3(model) => *model,
        LoadedArtifact::V2(_) => panic!("must bind as V3"),
    }
}

fn generate(
    model: &V3Model,
    prompt: &[u32],
    resume: Option<V3KvHandoff>,
    stop: &StopSignal,
    on_token: impl FnMut(u32, &str),
) -> (V3Generation, V3KvHandoff) {
    generate_v3_request(
        model,
        prompt,
        resume,
        BUDGET,
        SamplingConfig::default(),
        &EosConfig::empty(),
        None,
        stop,
        on_token,
    )
    .unwrap()
}

#[test]
fn a_stop_raised_mid_generation_ends_it_with_resumable_state() {
    let root = tempfile::tempdir().unwrap();
    let model = bind(root.path());
    let (whole, _) = generate(&model, &PROMPT, None, &StopSignal::default(), |_, _| {});
    assert_eq!(
        whole.ids.len(),
        BUDGET,
        "the fixture must not end by itself"
    );

    let stop = StopSignal::default();
    let mut seen = 0;
    let (cut, state) = generate(&model, &PROMPT, None, &stop, |_, _| {
        seen += 1;
        if seen == STOP_AFTER {
            stop.stop();
        }
    });
    assert_eq!(cut.ids, whole.ids[..STOP_AFTER]);

    // The state covers the tokens returned, so the next turn continues from
    // them as a fresh prefill would.
    let next = [state.absorbed_ids.as_slice(), &[6, 7]].concat();
    let go = StopSignal::default();
    let (resumed, _) = generate(&model, &next, Some(state), &go, |_, _| {});
    let (fresh, _) = generate(&model, &next, None, &go, |_, _| {});
    assert!(resumed.reused_prompt_tokens > 0);
    assert_eq!(resumed.ids, fresh.ids);
}

#[test]
fn a_request_stopped_before_it_starts_generates_nothing() {
    let root = tempfile::tempdir().unwrap();
    let model = bind(root.path());
    let stop = StopSignal::default();
    stop.stop();
    let (cut, _) = generate(&model, &PROMPT, None, &stop, |_, _| {});
    assert!(cut.ids.is_empty(), "{:?}", cut.ids);
}
