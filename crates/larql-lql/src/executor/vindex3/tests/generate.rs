//! `INFER … GENERATE` reads the model's operands from the container once. The prompt pass and the decode
//! session share one image, so a generation costs the store no more loads than a one-pass `INFER`.

use std::path::Path;

use larql_inference::test_utils::synthetic_tokenizer_json;
use larql_vindex::format::vindex3::fixtures::{
    encode_fixture_container, miniature_glimmer, G_VOCAB,
};

use super::super::generate::greedy_generate;
use crate::executor::{Backend, Session};
use crate::parser::parse;

const INFER: &str = "INFER \"[3]\" TOP 1;";
const GENERATE: &str = "INFER \"[3]\" TOP 1 GENERATE 4;";
const INSERT: &str = "INSERT INTO EDGES (entity, relation, target) VALUES (\"[3]\", \"capital\", \"[5]\") AT LAYER 1 MODE COMPOSE;";

fn bound(dir: &Path) -> Session {
    let checkpoint = dir.join("checkpoint");
    let container = dir.join("container");
    std::fs::create_dir_all(&checkpoint).unwrap();
    std::fs::create_dir_all(&container).unwrap();
    encode_fixture_container(miniature_glimmer, &checkpoint, &container, "loads-once");
    std::fs::write(
        container.join("tokenizer.json"),
        synthetic_tokenizer_json(G_VOCAB),
    )
    .unwrap();
    let mut session = Session::new();
    let path = container.display().to_string().replace('\\', "\\\\");
    run(&mut session, &format!("USE \"{path}\";"));
    session
}

fn run(session: &mut Session, statement: &str) -> Vec<String> {
    session.execute(&parse(statement).unwrap()).unwrap()
}

/// Operands the store read while `statement` ran.
fn loads(session: &mut Session, statement: &str) -> u64 {
    let count = |s: &Session| match &s.backend {
        Backend::Vindex3 { runtime, .. } => runtime.store().load_count(),
        _ => panic!("the session is bound to a VINDEX3 container"),
    };
    let before = count(session);
    run(session, statement);
    count(session) - before
}

#[test]
fn a_generation_loads_the_model_once() {
    let dir = tempfile::tempdir().unwrap();
    let mut session = bound(dir.path());
    let one_pass = loads(&mut session, INFER);
    assert!(one_pass > 0);
    assert_eq!(loads(&mut session, GENERATE), one_pass);
}

#[test]
fn an_edited_generation_loads_the_model_once() {
    let dir = tempfile::tempdir().unwrap();
    let mut session = bound(dir.path());
    run(&mut session, INSERT);
    let one_pass = loads(&mut session, INFER);
    assert!(one_pass > 0);
    assert_eq!(loads(&mut session, GENERATE), one_pass);
}

/// An empty prompt has no last position to continue from.
#[test]
fn a_prompt_of_no_tokens_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let session = bound(dir.path());
    let Backend::Vindex3 {
        runtime,
        tokenizer: Some(tokenizer),
        overlay,
        ..
    } = &session.backend
    else {
        panic!("the session is bound to a VINDEX3 container with a tokenizer")
    };
    let refused = greedy_generate(
        runtime,
        overlay,
        tokenizer,
        &[],
        1,
        &larql_inference::EosConfig::empty(),
    )
    .expect_err("an empty prompt must be refused")
    .to_string();
    assert!(refused.contains("v3 prefill failed"), "{refused}");
}
