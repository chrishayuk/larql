//! #907: a compose edit on an FFN with biases (GPT-2, GPT-Neo) would install
//! a feature that fires with the replaced slot's old bias. Until edits carry
//! the bias, `INSERT … MODE COMPOSE` and `APPLY PATCH` refuse such a layer
//! before anything changes, and a refused INSERT leaves no state behind and
//! no recording it opened (Gate B, B5). A bias-free container still installs.

use std::path::Path;

use larql_lql::{parse, Session};
use larql_vindex::format::vindex3::fixtures::{
    encode_fixture_container, miniature_glimmer, G_VOCAB,
};
use larql_vindex::format::vindex3::fixtures_bloom::{miniature_bloom, BLOOM_VOCAB};
use larql_vindex::format::vindex3::fixtures_gpt2::{
    miniature_gpt2, GPT2_HIDDEN, GPT2_LAYERS, GPT2_VOCAB,
};
use larql_vindex::format::vindex3::fixtures_gpt_neo::miniature_gpt_neo;
use larql_vindex::format::vindex3::fixtures_gptj::{miniature_gptj, GPTJ_VOCAB};
use larql_vindex::format::vindex3::fixtures_opt::{miniature_opt, OPT_VOCAB};
use larql_vindex::patch::core::encode_gate_vector;
use larql_vindex::{PatchOp, VindexPatch};

const GPT2_NAME: &str = "bias-refusal-gpt2";
const BIAS_REFUSAL: &str = "INSERT cannot yet edit an FFN with biases";
const ISSUE: &str = "#907";

/// The synthetic `[N]` ↔ id N tokenizer with spaced forms: a target is
/// encoded as `" {target}"`.
fn tokenizer_json(vocab: usize) -> String {
    let mut entries: Vec<String> = (0..vocab).map(|i| format!("\"[{i}]\":{i}")).collect();
    entries.extend((0..vocab).map(|i| format!("\" [{i}]\":{i}")));
    format!(
        "{{\"version\":\"1.0\",\"truncation\":null,\"padding\":null,\"added_tokens\":[],\
         \"normalizer\":null,\"pre_tokenizer\":null,\"post_processor\":null,\"decoder\":null,\
         \"model\":{{\"type\":\"WordLevel\",\"vocab\":{{{}}},\"unk_token\":\"[0]\"}}}}",
        entries.join(",")
    )
}

struct Container {
    _checkpoint: tempfile::TempDir,
    dir: tempfile::TempDir,
}

fn container(write: impl FnOnce(&Path), name: &str, vocab: usize) -> Container {
    let checkpoint = tempfile::tempdir().unwrap();
    let dir = tempfile::tempdir().unwrap();
    encode_fixture_container(write, checkpoint.path(), dir.path(), name);
    std::fs::write(dir.path().join("tokenizer.json"), tokenizer_json(vocab)).unwrap();
    Container {
        _checkpoint: checkpoint,
        dir,
    }
}

fn gpt2() -> Container {
    container(|d| drop(miniature_gpt2(d)), GPT2_NAME, GPT2_VOCAB)
}

fn lql_path(path: &Path) -> String {
    path.display().to_string().replace('\\', "\\\\")
}

fn try_run(session: &mut Session, stmt: &str) -> Result<Vec<String>, String> {
    let parsed = parse(stmt).unwrap_or_else(|e| panic!("parse {stmt}: {e}"));
    session.execute(&parsed).map_err(|e| e.to_string())
}

fn run(session: &mut Session, stmt: &str) -> Vec<String> {
    try_run(session, stmt).unwrap_or_else(|e| panic!("{stmt}: {e}"))
}

fn open(c: &Container) -> Session {
    let mut session = Session::new();
    run(
        &mut session,
        &format!("USE \"{}\";", lql_path(c.dir.path())),
    );
    session
}

fn compose_insert(layer: Option<usize>) -> String {
    let at = layer.map(|l| format!(" AT LAYER {l}")).unwrap_or_default();
    format!(
        r#"INSERT INTO EDGES (entity, relation, target) VALUES ("a", "b", "[5]"){at} MODE COMPOSE;"#
    )
}

/// Run `stmt`, expect it refused for the FFN biases, and expect the session
/// exactly as it was: overlay, caches, recording and counters.
fn assert_refused_unchanged(session: &mut Session, stmt: &str) -> String {
    let before = session.state_fingerprint();
    let err = try_run(session, stmt).expect_err("refused");
    assert!(
        err.contains(BIAS_REFUSAL) && err.contains(ISSUE),
        "{stmt}: {err}"
    );
    let changed = session.state_fingerprint().changed_since(&before);
    assert!(changed.is_empty(), "{stmt} changed {changed:?}");
    err
}

#[test]
fn compose_insert_on_gpt2_is_refused_at_every_layer() {
    let c = gpt2();
    let mut session = open(&c);
    // The default layer, then each layer named.
    assert_refused_unchanged(&mut session, &compose_insert(None));
    for layer in 0..GPT2_LAYERS {
        assert_refused_unchanged(&mut session, &compose_insert(Some(layer)));
    }
    // The refusals opened no recording: nothing is pending to save.
    let shown = run(&mut session, "SHOW PATCHES;").join("\n");
    assert!(!shown.contains("Auto-patch"), "{shown}");
}

#[test]
fn compose_insert_on_gpt_neo_is_refused() {
    let c = container(
        |d| drop(miniature_gpt_neo(d)),
        "bias-refusal-gpt-neo",
        GPT2_VOCAB,
    );
    let mut session = open(&c);
    assert_refused_unchanged(&mut session, &compose_insert(None));
}

#[test]
fn compose_insert_on_opt_is_refused() {
    let c = container(|d| drop(miniature_opt(d)), "bias-refusal-opt", OPT_VOCAB);
    let mut session = open(&c);
    assert_refused_unchanged(&mut session, &compose_insert(None));
}

#[test]
fn compose_insert_on_bloom_is_refused() {
    let c = container(
        |d| drop(miniature_bloom(d)),
        "bias-refusal-bloom",
        BLOOM_VOCAB,
    );
    let mut session = open(&c);
    assert_refused_unchanged(&mut session, &compose_insert(None));
}

#[test]
fn compose_insert_on_gptj_is_refused() {
    let c = container(|d| drop(miniature_gptj(d)), "bias-refusal-gptj", GPTJ_VOCAB);
    let mut session = open(&c);
    assert_refused_unchanged(&mut session, &compose_insert(None));
}

/// A refused INSERT inside an open recording leaves that recording as it was.
#[test]
fn a_refusal_inside_an_open_recording_records_nothing() {
    let c = gpt2();
    let mut session = open(&c);
    let vlp = c.dir.path().join("kept.vlp");
    run(
        &mut session,
        &format!(r#"BEGIN PATCH "{}";"#, lql_path(&vlp)),
    );
    assert_refused_unchanged(&mut session, &compose_insert(Some(0)));
}

fn vector_patch(op: fn(usize, Option<String>) -> PatchOp) -> VindexPatch {
    let v = Some(encode_gate_vector(&[0.5; GPT2_HIDDEN]));
    VindexPatch {
        version: 1,
        base_model: GPT2_NAME.into(),
        base_checksum: None,
        created_at: String::new(),
        description: Some("compose install on a biased FFN".into()),
        author: None,
        tags: vec![],
        operations: vec![op(0, v)],
    }
}

fn insert_op(layer: usize, v: Option<String>) -> PatchOp {
    PatchOp::Insert {
        layer,
        feature: 0,
        relation: Some("b".into()),
        entity: "a".into(),
        target: "[5]".into(),
        confidence: Some(0.9),
        gate_vector_b64: v.clone(),
        up_vector_b64: v.clone(),
        down_vector_b64: v,
        down_meta: None,
    }
}

fn update_op(layer: usize, v: Option<String>) -> PatchOp {
    PatchOp::Update {
        layer,
        feature: 0,
        gate_vector_b64: None,
        up_vector_b64: None,
        down_vector_b64: v,
        down_meta: None,
    }
}

/// A `.vlp` replayed with APPLY PATCH cannot install what INSERT refuses.
#[test]
fn apply_patch_with_vectors_on_gpt2_is_refused_whole() {
    let c = gpt2();
    let mut session = open(&c);
    for (name, op) in [
        ("insert.vlp", insert_op as fn(_, _) -> _),
        ("update.vlp", update_op),
    ] {
        let path = c.dir.path().join(name);
        vector_patch(op).save(&path).unwrap();
        let shown = run(&mut session, "SHOW PATCHES;");
        let err = assert_refused_unchanged(
            &mut session,
            &format!(r#"APPLY PATCH "{}";"#, lql_path(&path)),
        );
        assert!(err.contains("patch op 0"), "{err}");
        assert_eq!(run(&mut session, "SHOW PATCHES;"), shown);
    }
}

/// The refusal is for compose edits only: a KNN insert writes no FFN weight.
#[test]
fn knn_insert_on_gpt2_still_installs() {
    let c = gpt2();
    let mut session = open(&c);
    let out = run(
        &mut session,
        r#"INSERT INTO EDGES (entity, relation, target) VALUES ("a", "b", "[5]") MODE KNN;"#,
    );
    assert!(out.join("\n").contains("Inserted"), "{out:?}");
}

#[test]
fn compose_insert_on_a_bias_free_container_still_installs() {
    let c = container(miniature_glimmer, "bias-refusal-glimmer", G_VOCAB);
    let mut session = open(&c);
    let out = run(&mut session, &compose_insert(Some(1)));
    assert!(out.join("\n").contains("(compose overlay)"), "{out:?}");
}
