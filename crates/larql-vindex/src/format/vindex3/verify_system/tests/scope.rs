//! Verification scoped to one capability, as `encode --capability` is.

use larql_models::inventory::ArchitectureInventory;

use crate::format::vindex3::encode::{encode_system_for_capability, SYSTEM_GRAPH_JSON};
use crate::format::vindex3::plan::capability::Capability;
use crate::format::vindex3::plan::tests_support::glimmer_shaped_target_with;
use crate::format::vindex3::verify_system::{verify_system, verify_system_for, SystemVerification};

const TEXT: Option<Capability> = Some(Capability::TextGeneration);

struct TextOnly {
    _source: tempfile::TempDir,
    container: tempfile::TempDir,
    named: Vec<(String, ArchitectureInventory)>,
}

/// A checkpoint whose vision tower this build cannot resolve, encoded for
/// text generation.
fn encoded_for_text() -> TextOnly {
    let source = tempfile::tempdir().unwrap();
    let inventory = glimmer_shaped_target_with(source.path(), |config| {
        let vision = config["vision_config"].as_object_mut().unwrap();
        vision.remove("layer_norm_eps");
        vision.insert("some_unjudged_tower_fact".into(), serde_json::json!(7));
    });
    let named = vec![("target-artifact".to_string(), inventory)];
    let container = tempfile::tempdir().unwrap();
    encode_system_for_capability(&named, container.path(), Capability::TextGeneration).unwrap();
    TextOnly {
        _source: source,
        container,
        named,
    }
}

fn failed(verification: &SystemVerification) -> Vec<&str> {
    verification
        .semantic_failures()
        .map(|c| c.subject.as_str())
        .collect()
}

#[test]
fn a_text_container_verifies_for_text_and_not_as_a_whole_model() {
    let system = encoded_for_text();
    let whole = verify_system(&system.named, system.container.path()).unwrap();
    assert!(!whole.verified);
    assert_eq!(
        failed(&whole),
        ["plan.admissible", "vision.execution_surface"]
    );

    let text = verify_system_for(&system.named, system.container.path(), TEXT).unwrap();
    assert!(text.verified, "{:?}", failed(&text));
    assert_eq!(text.payloads.len(), whole.payloads.len());
}

/// The scope relaxes admission only: a changed text fact is still caught.
#[test]
fn a_mutated_text_component_fails_the_scoped_check() {
    let system = encoded_for_text();
    let path = system.container.path().join(SYSTEM_GRAPH_JSON);
    let mut graph: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let target = graph["components"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|c| c["id"] == "target")
        .unwrap();
    target["attention"][0]["window"] = serde_json::json!(32);
    crate::format::vindex3::fixtures::replace_graph(&path, graph.to_string());

    let text = verify_system_for(&system.named, system.container.path(), TEXT).unwrap();
    assert!(failed(&text).contains(&"component target"));
}

/// A capability this build cannot execute admits nothing.
#[test]
fn a_scope_with_no_executor_does_not_verify() {
    let system = encoded_for_text();
    let drafting = Some(Capability::Drafting);
    let verification = verify_system_for(&system.named, system.container.path(), drafting).unwrap();
    assert!(failed(&verification).contains(&"plan.admissible"));
}
