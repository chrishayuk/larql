//! A `DELETE` removes the fact it names and nothing else.

use super::*;

/// The steps a plan of the base and `directives` takes, or its refusal.
fn steps(dir: &Path, mut directives: Vec<VindexfileDirective>) -> Result<Vec<String>, String> {
    directives.insert(0, from_base());
    plan(dir, directives).map(|plan| describe(&plan))
}

#[test]
fn a_delete_of_a_fact_nothing_installed_is_refused() {
    let dir = workspace();
    let err = steps(dir.path(), vec![delete("France", "capital", "Paris")]).unwrap_err();
    assert!(err.contains("France") && err.contains("capital"), "{err}");
    assert!(err.contains("PATCH"), "the refusal says what to use: {err}");
}

#[test]
fn a_delete_matches_entity_relation_and_target() {
    let dir = workspace();
    let installed = || insert("Acme", "hq", "London");
    assert_eq!(
        steps(
            dir.path(),
            vec![installed(), delete("Acme", "hq", "London")]
        )
        .unwrap(),
        ["insert Acme/hq/London", "delete Acme/hq"]
    );
    for (entity, relation, target) in [
        ("Acme", "ceo", "London"),
        ("Other", "hq", "London"),
        ("Acme", "hq", "Paris"),
    ] {
        let err = steps(
            dir.path(),
            vec![installed(), delete(entity, relation, target)],
        )
        .unwrap_err();
        assert!(err.contains(entity) && err.contains(relation), "{err}");
    }
}

#[test]
fn a_deleted_fact_cannot_be_deleted_twice() {
    let dir = workspace();
    let gone = || delete("Acme", "hq", "London");
    assert!(steps(
        dir.path(),
        vec![insert("Acme", "hq", "London"), gone(), gone()]
    )
    .is_err());
}

#[test]
fn a_patch_slot_is_deleted_by_slot_unless_the_patch_gave_it_up() {
    let dir = workspace();
    let patch = patch(
        dir.path(),
        vec![
            slot_insert("France", 3),
            // Each of these slots no longer holds the fact it was given.
            slot_insert("Spain", 4),
            PatchOp::Delete {
                layer: 1,
                feature: 4,
                reason: None,
            },
            slot_insert("Italy", 5),
            PatchOp::Update {
                layer: 1,
                feature: 5,
                gate_vector_b64: None,
                up_vector_b64: None,
                down_vector_b64: None,
                down_meta: None,
            },
            slot_insert("Malta", 6),
            slot_insert("Greece", 6),
        ],
    );
    for (entity, slot) in [("France", 3), ("Greece", 6)] {
        assert_eq!(
            steps(
                dir.path(),
                vec![patch.clone(), delete(entity, "capital", "Lyon")]
            )
            .unwrap(),
            [
                "patch facts.vlp".to_string(),
                format!("delete [(1, {slot})]")
            ]
        );
    }
    for entity in ["Spain", "Italy", "Malta"] {
        let err = steps(
            dir.path(),
            vec![patch.clone(), delete(entity, "capital", "Lyon")],
        )
        .unwrap_err();
        assert!(err.contains(entity), "{err}");
    }
}

#[test]
fn retrieval_facts_follow_the_patch_operations_that_change_them() {
    let dir = workspace();
    let patch = patch(
        dir.path(),
        vec![
            knn_insert("Acme", "hq", "London"),
            knn_insert("Acme", "ceo", "Jane"),
            knn_insert("Globex", "hq", "Paris"),
            knn_insert("Initech", "hq", "Austin"),
            PatchOp::DeleteKnn {
                entity: "globex".into(),
            },
            PatchOp::DeleteKnnFact {
                entity: "ACME".into(),
                relation: "CEO".into(),
            },
            PatchOp::UpdateKnnFact {
                entity: "Initech".into(),
                relation: "hq".into(),
                target: "Dallas".into(),
                target_id: 2,
                confidence: None,
            },
        ],
    );
    let after = |fact: VindexfileDirective| steps(dir.path(), vec![patch.clone(), fact]);
    assert_eq!(
        after(delete("Acme", "hq", "London")).unwrap(),
        ["patch facts.vlp", "delete Acme/hq"]
    );
    assert_eq!(
        after(delete("Initech", "hq", "Dallas")).unwrap(),
        ["patch facts.vlp", "delete Initech/hq"]
    );
    for gone in [
        delete("Acme", "ceo", "Jane"),
        delete("Globex", "hq", "Paris"),
        delete("Initech", "hq", "Austin"),
    ] {
        assert!(after(gone).is_err());
    }
}

/// The retrieval store removes by entity and relation, so a delete that would
/// take a second target with it is refused rather than half-honoured.
#[test]
fn a_delete_that_would_take_another_fact_with_it_is_refused() {
    let dir = workspace();
    let mut store = KnnStore::default();
    for target in ["London", "Paris"] {
        store.add(
            0,
            vec![1.0, 0.0],
            1,
            target.into(),
            "Acme".into(),
            "hq".into(),
            1.0,
        );
    }
    let path: PathBuf = dir.path().join(BASE).join(KNN_STORE_BIN);
    store.save(&path).unwrap();
    let err = steps(dir.path(), vec![delete("Acme", "hq", "London")]).unwrap_err();
    assert!(err.contains("Paris"), "{err}");

    // With one target the base's stored fact is deletable.
    store.remove_by_entity("Acme");
    store.add(
        0,
        vec![1.0, 0.0],
        1,
        "London".into(),
        "Acme".into(),
        "hq".into(),
        1.0,
    );
    store.save(&path).unwrap();
    assert_eq!(
        steps(dir.path(), vec![delete("Acme", "hq", "London")]).unwrap(),
        ["delete Acme/hq"]
    );
}
