//! The artifact identity names the graph a container holds, whether or not
//! its index records a digest of it.

use super::super::distributed::artifact_identity;
use super::*;
use larql_vindex::format::filenames::INDEX_JSON;
use larql_vindex::format::vindex3::encode::SYSTEM_GRAPH_JSON;
use larql_vindex::format::vindex3::opplan::ComponentOpPlan;

const CHANGED_WINDOW: u32 = 32;

/// A container as a release without `system_graph_sha256` wrote it.
fn unsealed() -> tempfile::TempDir {
    let container = container_with(miniature_glimmer);
    let path = container.path().join(INDEX_JSON);
    let mut index: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    index
        .as_object_mut()
        .unwrap()
        .remove("system_graph_sha256")
        .expect("a new container records one");
    std::fs::write(path, index.to_string()).unwrap();
    container
}

fn plan_of(container: &Path) -> ComponentOpPlan {
    let inspection = inspect_container(container, false).unwrap();
    plan_component_ops(&inspection, container, COMPONENT)
        .unwrap()
        .plan
        .expect("the fixture closes")
}

/// With the plan held fixed, so it is the graph that moves the identity.
#[test]
fn a_changed_graph_changes_the_identity_of_a_container_without_a_digest() {
    let container = unsealed();
    let plan = plan_of(container.path());
    let before = artifact_identity(container.path(), &plan).unwrap();
    assert_eq!(
        before,
        artifact_identity(container.path(), &plan).unwrap(),
        "the same container has one identity"
    );

    let path = container.path().join(SYSTEM_GRAPH_JSON);
    let mut graph: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let component = graph["components"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|c| c["id"] == COMPONENT)
        .unwrap();
    assert_ne!(component["attention"][0]["window"], CHANGED_WINDOW);
    component["attention"][0]["window"] = CHANGED_WINDOW.into();
    std::fs::write(path, graph.to_string()).unwrap();

    assert_ne!(before, artifact_identity(container.path(), &plan).unwrap());
}
