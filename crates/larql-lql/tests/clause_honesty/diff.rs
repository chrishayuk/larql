//! DIFF, and the patch `INTO PATCH` writes.

use larql_lql::Session;
use larql_vindex::format::filenames::KNN_STORE_BIN;
use larql_vindex::{PatchOp, VindexPatch};

use crate::support::*;

const PROMPTS: [&str; 3] = ["[1]", "[2]", "[5]"];

fn predictions(session: &mut Session) -> Vec<String> {
    PROMPTS
        .iter()
        .flat_map(|prompt| {
            run(session, &format!("INFER \"{prompt}\" TOP 5;"))
                .lines()
                .filter(|line| !line.trim_end().ends_with("ms"))
                .map(str::to_string)
                .collect::<Vec<_>>()
        })
        .collect()
}

fn edited(base: &std::path::Path) -> Session {
    let mut session = bound(base);
    insert(
        &mut session,
        ["[1]", "capital", "[7]"],
        "AT LAYER 1 MODE COMPOSE",
    );
    insert(
        &mut session,
        ["[2]", "language", "[9]"],
        "AT LAYER 0 MODE KNN",
    );
    session
}

#[test]
fn diff_into_patch_reproduces_the_session_it_was_taken_from() {
    let base = v2_vindex();
    let mut session = edited(base.path());
    let out = tempfile::tempdir().unwrap();
    let patch = out.path().join("edits.vlp");
    let said = run(
        &mut session,
        &format!(
            "DIFF \"{}\" CURRENT INTO PATCH \"{}\";",
            lql_path(base.path()),
            lql_path(&patch)
        ),
    );
    assert!(said.contains("KNN"), "{said}");

    let written = VindexPatch::load(&patch).unwrap();
    let vectors = written.operations.iter().any(|op| {
        matches!(op, PatchOp::Insert {
            entity, relation, gate_vector_b64: Some(_), down_vector_b64: Some(_), ..
        } if entity == "[1]" && relation.as_deref() == Some("capital"))
    });
    assert!(
        vectors,
        "the composed slot's vectors are the edit: {written:?}"
    );
    assert!(written
        .operations
        .iter()
        .any(|op| matches!(op, PatchOp::InsertKnn { entity, .. } if entity == "[2]")));

    let mut replayed = bound(base.path());
    let pristine = predictions(&mut replayed);
    run(
        &mut replayed,
        &format!("APPLY PATCH \"{}\";", lql_path(&patch)),
    );
    let answers = predictions(&mut replayed);
    assert_ne!(
        answers, pristine,
        "the edits must move an answer, or this proves nothing"
    );
    assert_eq!(answers, predictions(&mut session));
}

#[test]
fn a_changed_or_removed_knn_fact_is_replayed_too() {
    // Base holds two facts on disk; the session forgets one and rewrites the other.
    let source = v2_vindex();
    let compiled = tempfile::tempdir().unwrap();
    let base = compiled.path().join("base.vindex");
    let mut session = bound(source.path());
    insert(
        &mut session,
        ["[1]", "capital", "[7]"],
        "AT LAYER 0 MODE KNN",
    );
    insert(
        &mut session,
        ["[2]", "language", "[9]"],
        "AT LAYER 0 MODE KNN",
    );
    run(
        &mut session,
        &format!("COMPILE CURRENT INTO VINDEX \"{}\";", lql_path(&base)),
    );
    assert!(base.join(KNN_STORE_BIN).exists());

    let mut session = bound(&base);
    let one = tempfile::tempdir().unwrap();
    let only_second = one.path().join("second.vindex");
    let mut other = bound(source.path());
    insert(
        &mut other,
        ["[2]", "language", "[3]"],
        "AT LAYER 0 MODE KNN",
    );
    run(
        &mut other,
        &format!(
            "COMPILE CURRENT INTO VINDEX \"{}\";",
            lql_path(&only_second)
        ),
    );
    let patch = one.path().join("p.vlp");
    let said = run(
        &mut session,
        &format!(
            "DIFF CURRENT \"{}\" INTO PATCH \"{}\";",
            lql_path(&only_second),
            lql_path(&patch)
        ),
    );
    assert!(said.contains("removed") && said.contains("added"), "{said}");
    run(
        &mut session,
        &format!("APPLY PATCH \"{}\";", lql_path(&patch)),
    );
    assert_eq!(
        predictions(&mut session),
        predictions(&mut bound(&only_second))
    );
}

#[test]
fn a_difference_no_patch_can_hold_is_refused_and_nothing_is_written() {
    let base = v2_vindex();
    let mut session = edited(base.path());
    let out = tempfile::tempdir().unwrap();
    let patch = out.path().join("p.vlp");
    let (base_path, patch_path) = (lql_path(base.path()), lql_path(&patch));

    // CURRENT first: the patch would have to take the inserted vectors back.
    let err = refused(
        &mut session,
        &format!("DIFF CURRENT \"{base_path}\" INTO PATCH \"{patch_path}\";"),
    );
    assert!(err.contains("holds inserted vectors"), "{err}");

    // A filter that hides KNN differences cannot stand for the whole patch.
    let err = refused(
        &mut session,
        &format!("DIFF \"{base_path}\" CURRENT LAYER 1 INTO PATCH \"{patch_path}\";"),
    );
    assert!(err.contains("different KNN facts"), "{err}");

    // Compiled weights are stored bytes, not slot edits.
    let compiled = out.path().join("compiled.vindex");
    run(
        &mut session,
        &format!("COMPILE CURRENT INTO VINDEX \"{}\";", lql_path(&compiled)),
    );
    let err = refused(
        &mut Session::new(),
        &format!(
            "DIFF \"{base_path}\" \"{}\" INTO PATCH \"{patch_path}\";",
            lql_path(&compiled)
        ),
    );
    assert!(err.contains(".bin differs between"), "{err}");
    assert!(!patch.exists());
}

#[test]
fn relation_selects_the_labelled_slots_and_is_refused_without_labels() {
    let base = v2_vindex();
    let mut session = bound(base.path());
    let base_path = lql_path(base.path());
    let err = refused(
        &mut session,
        &format!("DIFF \"{base_path}\" CURRENT RELATION \"capital\";"),
    );
    assert!(err.contains("needs relation labels"), "{err}");

    insert(
        &mut session,
        ["[1]", "capital", "[7]"],
        "AT LAYER 1 MODE COMPOSE",
    );
    insert(
        &mut session,
        ["[2]", "language", "[9]"],
        "AT LAYER 1 MODE COMPOSE",
    );
    insert(
        &mut session,
        ["[3]", "currency", "[4]"],
        "AT LAYER 1 MODE KNN",
    );
    let rows = |out: &str| out.lines().filter(|line| line.starts_with("L1 ")).count();
    let all = run(&mut session, &format!("DIFF \"{base_path}\" CURRENT;"));
    assert_eq!(rows(&all), 3, "{all}");
    let one = run(
        &mut session,
        &format!("DIFF \"{base_path}\" CURRENT RELATION \"Capital\";"),
    );
    assert_eq!(rows(&one), 1, "{one}");
    assert!(one.contains("[7]") && !one.contains("[9]"), "{one}");
}
