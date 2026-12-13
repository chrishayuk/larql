//! A graph the index does not describe is refused by every reader, and a
//! container that never recorded a digest stays readable and says so.

use std::path::Path;

use super::*;
use crate::format::filenames::INDEX_JSON;
use crate::format::vindex3::check_container_structure;
use crate::format::vindex3::compile::bake_container;
use crate::format::vindex3::encode::SYSTEM_GRAPH_JSON;
use crate::format::vindex3::fixtures::{dense_f32_model, encode_fixture_container, replace_graph};
use crate::format::vindex3::inspect::inspect_container;
use crate::format::vindex3::opplan::exec::operands::OperandOverrides;
use crate::format::vindex3::represent::source_identity::read_source_identity;

const DIGEST_FIELD: &str = "system_graph_sha256";
const REFUSAL: &str = "this graph is not the one the container was written with";

fn container() -> tempfile::TempDir {
    let checkpoint = tempfile::tempdir().unwrap();
    let container = tempfile::tempdir().unwrap();
    encode_fixture_container(
        dense_f32_model,
        checkpoint.path(),
        container.path(),
        "target",
    );
    container
}

/// The container as a release without the field wrote it.
fn unsealed() -> tempfile::TempDir {
    let container = container();
    edit_index(container.path(), |index| {
        index.remove(DIGEST_FIELD).expect("a new container has one");
    });
    container
}

fn edit_index(root: &Path, edit: impl FnOnce(&mut serde_json::Map<String, serde_json::Value>)) {
    let path = root.join(INDEX_JSON);
    let mut index: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    edit(index.as_object_mut().unwrap());
    std::fs::write(path, index.to_string()).unwrap();
}

/// The graph with every attention layer scaling its scores differently: valid
/// in itself, and a different model.
fn another_model(root: &Path) -> String {
    let mut graph: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join(SYSTEM_GRAPH_JSON)).unwrap()).unwrap();
    let execution = &mut graph["components"][0]["execution"];
    let before = execution.clone();
    scale_attention(execution);
    assert_ne!(*execution, before, "the fixture records an attention scale");
    graph.to_string()
}

fn scale_attention(value: &mut serde_json::Value) {
    match value {
        serde_json::Value::Object(fields) => {
            for (name, field) in fields {
                match field.as_f64().filter(|_| name.contains("scale")) {
                    Some(scale) => *field = (scale * 2.0).into(),
                    None => scale_attention(field),
                }
            }
        }
        serde_json::Value::Array(items) => items.iter_mut().for_each(scale_attention),
        _ => {}
    }
}

fn refusals(root: &Path) -> Vec<String> {
    vec![
        inspect_container(root, false)
            .map(drop)
            .unwrap_err()
            .to_string(),
        check_container_structure(root, false)
            .unwrap_err()
            .to_string(),
        read_source_identity(root)
            .map(drop)
            .unwrap_err()
            .to_string(),
    ]
}

#[test]
fn an_encoded_container_covers_its_graph() {
    let container = container();
    let inspection = inspect_container(container.path(), true).unwrap();
    let graph = std::fs::read(container.path().join(SYSTEM_GRAPH_JSON)).unwrap();
    assert_eq!(
        inspection.index.system_graph_sha256,
        Some(hash_bytes(&graph))
    );
    assert!(inspection.index.uncovered().is_empty());
}

#[test]
fn a_changed_graph_is_refused_by_every_reader() {
    let container = container();
    let path = container.path().join(SYSTEM_GRAPH_JSON);
    let changed = another_model(container.path());
    std::fs::write(&path, &changed).unwrap();
    for why in refusals(container.path()) {
        assert!(why.contains(REFUSAL), "{why}");
    }
    // The same graph is a valid model once the index describes it.
    replace_graph(&path, &changed);
    inspect_container(container.path(), false).unwrap();
}

#[test]
fn a_container_without_a_digest_is_read_and_reported_as_not_covered() {
    let container = unsealed();
    let inspection = inspect_container(container.path(), true).unwrap();
    assert!(inspection.is_coherent(), "{:?}", inspection.defects);
    let [gap] = inspection.index.uncovered().try_into().unwrap();
    let gap: String = gap;
    assert!(gap.contains(SYSTEM_GRAPH_JSON), "{gap}");
}

/// Evidence recorded against a container must not be orphaned because the
/// same container was encoded again by a release that writes the field.
#[test]
fn the_digest_does_not_change_which_model_a_container_is() {
    let container = container();
    let sealed = read_source_identity(container.path()).unwrap();
    edit_index(container.path(), |index| {
        index.remove(DIGEST_FIELD);
    });
    let unsealed = read_source_identity(container.path()).unwrap();
    assert_eq!(sealed.semantic, unsealed.semantic);
}

#[test]
fn a_graph_that_cannot_be_read_is_named() {
    let container = container();
    std::fs::remove_file(container.path().join(SYSTEM_GRAPH_JSON)).unwrap();
    for why in refusals(container.path()) {
        assert!(why.contains("read system_graph.json"), "{why}");
    }
}

/// A new container covers its graph even when the one it came from predates
/// the field.
#[test]
fn a_container_compiled_from_an_unsealed_one_is_sealed() {
    let source = unsealed();
    let parent = tempfile::tempdir().unwrap();
    let out = parent.path().join("compiled.vindex3");
    bake_container(source.path(), &OperandOverrides::new(), &out).unwrap();
    let compiled = inspect_container(&out, true).unwrap();
    assert!(compiled.index.uncovered().is_empty());
    let source = inspect_container(source.path(), false).unwrap();
    assert_eq!(source.index.uncovered().len(), 1, "the source is untouched");
}

/// Writing a new container from one whose graph was changed must not make
/// the change legitimate.
#[test]
fn a_mismatched_digest_is_refused_by_a_compile_and_never_replaced() {
    let source = container();
    let changed = another_model(source.path());
    std::fs::write(source.path().join(SYSTEM_GRAPH_JSON), &changed).unwrap();
    let index = std::fs::read(source.path().join(INDEX_JSON)).unwrap();
    let parent = tempfile::tempdir().unwrap();
    let out = parent.path().join("compiled.vindex3");
    let why = bake_container(source.path(), &OperandOverrides::new(), &out)
        .map(drop)
        .unwrap_err()
        .to_string();
    assert!(why.contains(REFUSAL), "{why}");
    assert!(!out.exists(), "nothing is written");
    let mut copied = inspect_index(source.path());
    assert!(copied.seal_graph_in(source.path()).is_err());
    assert_eq!(
        std::fs::read(source.path().join(INDEX_JSON)).unwrap(),
        index
    );
}

#[test]
fn a_malformed_digest_is_refused() {
    for malformed in ["", "not a digest"] {
        let container = container();
        edit_index(container.path(), |index| {
            index.insert(DIGEST_FIELD.into(), malformed.into());
        });
        for why in refusals(container.path()) {
            assert!(why.contains(REFUSAL), "{why}");
        }
    }
}

fn inspect_index(root: &Path) -> Vindex3Index {
    serde_json::from_slice(&std::fs::read(root.join(INDEX_JSON)).unwrap()).unwrap()
}
