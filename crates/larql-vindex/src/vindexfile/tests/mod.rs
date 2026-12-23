use std::path::{Path, PathBuf};

use super::plan::resolve_vindexfile_path;
use super::*;
use crate::format::filenames::KNN_STORE_BIN;
use crate::patch::core::{encode_gate_vector, PatchOp, VindexPatch};
use crate::patch::knn_store::KnnStore;

mod deletes;
mod refusals;

const BASE: &str = "base.vindex";
const PATCH: &str = "facts.vlp";
const MODEL: &str = "test/vindexfile";

/// A directory with an (empty) base vindex to resolve `FROM` against. A plan
/// reads nothing from a base but its retrieval store.
fn workspace() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir(dir.path().join(BASE)).unwrap();
    dir
}

fn from_base() -> VindexfileDirective {
    VindexfileDirective::From(BASE.into())
}

fn insert(entity: &str, relation: &str, target: &str) -> VindexfileDirective {
    VindexfileDirective::Insert {
        entity: entity.into(),
        relation: relation.into(),
        target: target.into(),
    }
}

fn delete(entity: &str, relation: &str, target: &str) -> VindexfileDirective {
    VindexfileDirective::Delete {
        entity: entity.into(),
        relation: relation.into(),
        target: target.into(),
    }
}

/// Save `operations` as the workspace's patch and name it in a directive.
fn patch(dir: &Path, operations: Vec<PatchOp>) -> VindexfileDirective {
    VindexPatch {
        version: 1,
        base_model: MODEL.into(),
        base_checksum: None,
        created_at: String::new(),
        description: None,
        author: None,
        tags: Vec::new(),
        operations,
    }
    .save(&dir.join(PATCH))
    .unwrap();
    VindexfileDirective::Patch(PATCH.into())
}

fn slot_insert(entity: &str, feature: usize) -> PatchOp {
    PatchOp::Insert {
        layer: 1,
        feature,
        relation: Some("capital".into()),
        entity: entity.into(),
        target: "Lyon".into(),
        confidence: None,
        gate_vector_b64: None,
        up_vector_b64: None,
        down_vector_b64: None,
        down_meta: None,
    }
}

fn knn_insert(entity: &str, relation: &str, target: &str) -> PatchOp {
    PatchOp::InsertKnn {
        layer: 0,
        entity: entity.into(),
        relation: relation.into(),
        target: target.into(),
        target_id: 1,
        confidence: None,
        key_vector_b64: encode_gate_vector(&[1.0, 0.0]),
    }
}

fn plan(dir: &Path, directives: Vec<VindexfileDirective>) -> Result<VindexfilePlan, String> {
    let vf = Vindexfile {
        directives,
        stages: vec![],
    };
    plan_vindexfile_build(&vf, None, dir).map_err(|e| e.to_string())
}

/// The steps in a form a test can compare.
fn describe(plan: &VindexfilePlan) -> Vec<String> {
    plan.steps
        .iter()
        .map(|step| match step {
            VindexfileStep::ApplyPatch { reference, .. } => format!("patch {reference}"),
            VindexfileStep::Insert {
                entity,
                relation,
                target,
            } => format!("insert {entity}/{relation}/{target}"),
            VindexfileStep::DeleteSlots(patch) => {
                assert_eq!(patch.base_model, MODEL);
                let slots: Vec<_> = patch
                    .operations
                    .iter()
                    .map(|op| op.key().unwrap())
                    .collect();
                format!("delete {slots:?}")
            }
            VindexfileStep::DeleteFact { entity, relation } => {
                format!("delete {entity}/{relation}")
            }
        })
        .collect()
}

#[test]
fn a_plan_keeps_every_edit_in_file_order() {
    let dir = workspace();
    let patch = patch(dir.path(), vec![slot_insert("France", 3)]);
    let plan = plan(
        dir.path(),
        vec![
            from_base(),
            insert("Acme", "hq", "London"),
            patch,
            insert("Globex", "hq", "Paris"),
        ],
    )
    .unwrap();
    assert_eq!(plan.base, dir.path().join(BASE));
    assert_eq!(
        describe(&plan),
        [
            "insert Acme/hq/London",
            "patch facts.vlp",
            "insert Globex/hq/Paris"
        ]
    );
}

#[test]
fn a_stage_adds_its_directives_after_the_shared_ones() {
    let dir = workspace();
    let vf = Vindexfile {
        directives: vec![insert("Acme", "hq", "London")],
        stages: vec![VindexfileStage {
            name: "prod".into(),
            directives: vec![from_base(), insert("Acme", "ceo", "Jane")],
        }],
    };
    let plan = plan_vindexfile_build(&vf, Some("prod"), dir.path()).unwrap();
    assert_eq!(
        describe(&plan),
        ["insert Acme/hq/London", "insert Acme/ceo/Jane"]
    );
    let err = plan_vindexfile_build(&vf, Some("dev"), dir.path()).unwrap_err();
    assert!(err.to_string().contains("stage not found: dev"), "{err}");
}

#[test]
fn local_paths_resolve_against_the_working_directory() {
    let dir = workspace();
    assert_eq!(
        resolve_vindexfile_path(BASE, dir.path()).unwrap(),
        dir.path().join(BASE)
    );
    let err = resolve_vindexfile_path("nope.vindex", dir.path()).unwrap_err();
    assert!(err.to_string().contains("path not found"), "{err}");
}

#[test]
fn http_urls_are_not_yet_implemented() {
    let dir = workspace();
    for url in ["https://example.com/v", "http://example.com/v"] {
        let err = resolve_vindexfile_path(url, dir.path()).unwrap_err();
        assert!(err.to_string().contains("not yet implemented"), "{err}");
    }
}

#[test]
fn hf_references_dispatch_to_the_hf_resolver() {
    // An invalid repo id never reaches the network; what matters is that the
    // refusal is the resolver's, not the local-path or URL one.
    let dir = workspace();
    let err = resolve_vindexfile_path("hf://", dir.path())
        .unwrap_err()
        .to_string();
    assert!(!err.contains("path not found"), "{err}");
    assert!(!err.contains("not yet implemented"), "{err}");
}
