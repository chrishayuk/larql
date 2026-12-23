use std::path::Path;

use larql_inference::test_utils::{
    synthetic_tokenizer_json, write_synthetic_model_dir, write_synthetic_q4k_model_dir,
};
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

/// Give the vindex bands of its own: knowledge is layer 1 alone.
pub fn declare_bands(vindex: &Path) {
    let index = vindex.join(larql_vindex::format::filenames::INDEX_JSON);
    let mut config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&index).unwrap()).unwrap();
    config["layer_bands"] =
        serde_json::json!({"syntax": [0, 0], "knowledge": [1, 1], "output": [1, 1]});
    std::fs::write(&index, config.to_string()).unwrap();
}

/// Enough composed facts on both layers that a residual's nearest features
/// hold some with a record.
pub fn seed(session: &mut Session) {
    for (i, target) in ["Alpha", "Bravo", "Charlie", "Delta", "Echo", "Foxtrot"]
        .iter()
        .enumerate()
    {
        for layer in 0..2 {
            insert(
                session,
                [&format!("[{i}]"), &format!("rel{i}x{layer}"), target],
                &format!("AT LAYER {layer} MODE COMPOSE"),
            );
        }
    }
}

/// Say that the vindex holds no model weights, as a browse extraction does.
pub fn declare_no_weights(vindex: &Path) {
    let index = vindex.join(larql_vindex::format::filenames::INDEX_JSON);
    let mut config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&index).unwrap()).unwrap();
    config["has_model_weights"] = false.into();
    std::fs::write(&index, config.to_string()).unwrap();
}

/// Make the fixture's tokenizer split a text at its spaces, so `"[1] [2]"` is
/// two tokens. As written it reads the whole text as one.
pub fn split_at_spaces(vindex: &Path) {
    let path = vindex.join("tokenizer.json");
    let mut tokenizer: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    tokenizer["pre_tokenizer"] = serde_json::json!({"type": "WhitespaceSplit"});
    std::fs::write(&path, tokenizer.to_string()).unwrap();
}

/// A VINDEX2 vindex whose weights are Q4_K.
pub fn q4k_vindex() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    write_synthetic_q4k_model_dir(dir.path()).unwrap();
    dir
}

/// A session on live weights, with the checkpoint it reads.
pub fn weight_session() -> (Session, tempfile::TempDir) {
    let checkpoint = tempfile::tempdir().unwrap();
    miniature_glimmer(checkpoint.path());
    std::fs::write(
        checkpoint.path().join("tokenizer.json"),
        synthetic_tokenizer_json(G_VOCAB),
    )
    .unwrap();
    let mut session = Session::new();
    run(
        &mut session,
        &format!("USE MODEL \"{}\";", lql_path(checkpoint.path())),
    );
    (session, checkpoint)
}

/// The prompt a `MODE KNN` insert of `fact` captures its key from, so the
/// fact answers it.
pub fn insert_knn(session: &mut Session, fact: [&str; 3]) -> String {
    insert(session, fact, "AT LAYER 0 MODE KNN");
    format!("The {} of {} is", fact[1], fact[0])
}
