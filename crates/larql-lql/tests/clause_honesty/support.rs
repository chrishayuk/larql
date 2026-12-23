use std::path::Path;

use larql_inference::test_utils::{synthetic_tokenizer_json, write_synthetic_model_dir};
use larql_lql::{parse, Session};
use larql_vindex::format::vindex3::fixtures::{
    encode_fixture_container, miniature_glimmer, G_VOCAB,
};

pub fn lql_path(path: impl AsRef<Path>) -> String {
    path.as_ref().display().to_string().replace('\\', "\\\\")
}

pub fn try_run(session: &mut Session, sql: &str) -> Result<String, String> {
    let statement = parse(sql).map_err(|e| format!("parse {sql}: {e}"))?;
    session
        .execute(&statement)
        .map(|lines| lines.join("\n"))
        .map_err(|e| e.to_string())
}

pub fn run(session: &mut Session, sql: &str) -> String {
    try_run(session, sql).unwrap_or_else(|e| panic!("{sql}: {e}"))
}

pub fn refused(session: &mut Session, sql: &str) -> String {
    match try_run(session, sql) {
        Err(e) => e,
        Ok(out) => panic!("{sql} must be refused, got:\n{out}"),
    }
}

pub fn bound(path: &Path) -> Session {
    let mut session = Session::new();
    run(&mut session, &format!("USE \"{}\";", lql_path(path)));
    session
}

/// A VINDEX2 vindex with model weights.
pub fn v2_vindex() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    write_synthetic_model_dir(dir.path()).unwrap();
    dir
}

pub fn v3_container() -> tempfile::TempDir {
    let checkpoint = tempfile::tempdir().unwrap();
    let container = tempfile::tempdir().unwrap();
    encode_fixture_container(
        miniature_glimmer,
        checkpoint.path(),
        container.path(),
        "clause-fixture",
    );
    std::fs::write(
        container.path().join("tokenizer.json"),
        synthetic_tokenizer_json(G_VOCAB),
    )
    .unwrap();
    container
}

pub fn insert(session: &mut Session, fact: [&str; 3], rest: &str) -> String {
    let [entity, relation, target] = fact;
    run(
        session,
        &format!(
            r#"INSERT INTO EDGES (entity, relation, target) VALUES ("{entity}", "{relation}", "{target}") {rest};"#
        ),
    )
}
