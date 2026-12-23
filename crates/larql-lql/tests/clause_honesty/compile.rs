//! COMPILE clauses and the files it carries.

#[cfg(unix)]
use larql_vindex::format::filenames::DOWN_WEIGHTS_BIN;

use crate::support::*;

fn conflicting_patches(session: &mut larql_lql::Session, dir: &std::path::Path) {
    let vector = larql_vindex::patch::core::encode_gate_vector(
        &[0.1; larql_vindex::format::vindex3::fixtures::G_HIDDEN],
    );
    for (name, target) in [("one", "[7]"), ("two", "[9]")] {
        let model = "clause-fixture";
        let op = |layer: usize, feature: usize| {
            serde_json::json!({"op": "insert", "layer": layer, "feature": feature,
                "relation": name, "entity": "[1]", "target": target, "confidence": 0.9,
                "gate_vector_b64": vector,
                "up_vector_b64": vector,
                "down_vector_b64": vector,
                "down_meta": {"t": target, "i": 7, "c": 0.9}})
        };
        let path = dir.join(format!("{name}.vlp"));
        let patch = serde_json::json!({"version": 1, "base_model": model, "created_at": "",
            "operations": [op(0, 1)]});
        std::fs::write(&path, patch.to_string()).unwrap();
        run(session, &format!("APPLY PATCH \"{}\";", lql_path(&path)));
    }
}

#[test]
fn v3_on_conflict_fail_refuses_a_collision_and_the_others_report_it() {
    let container = v3_container();
    let dir = tempfile::tempdir().unwrap();
    let mut session = bound(container.path());
    conflicting_patches(&mut session, dir.path());
    let out = dir.path().join("out.v3");
    let compile =
        |rest: &str| format!("COMPILE CURRENT INTO VINDEX \"{}\" {rest};", lql_path(&out));
    let err = refused(&mut session, &compile("ON CONFLICT FAIL"));
    assert!(
        err.contains("1 colliding slot(s): L0/F1 (2 writes)"),
        "{err}"
    );
    assert!(!out.exists());
    let said = run(&mut session, &compile("ON CONFLICT HIGHEST_CONFIDENCE"));
    assert!(said.contains("resolves like LAST_WINS"), "{said}");
}

#[test]
#[cfg(unix)]
fn a_linked_down_weights_file_is_carried_as_its_bytes() {
    // A Hub cache snapshot is a tree of links into a blob store.
    let blobs = v2_vindex();
    let snapshot = tempfile::tempdir().unwrap();
    for entry in std::fs::read_dir(blobs.path()).unwrap() {
        let entry = entry.unwrap();
        std::os::unix::fs::symlink(entry.path(), snapshot.path().join(entry.file_name())).unwrap();
    }
    let down = blobs.path().join(DOWN_WEIGHTS_BIN);
    if !down.exists() {
        std::fs::write(&down, b"down weights").unwrap();
        std::os::unix::fs::symlink(&down, snapshot.path().join(DOWN_WEIGHTS_BIN)).unwrap();
    }
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("out.vindex");
    run(
        &mut bound(snapshot.path()),
        &format!("COMPILE CURRENT INTO VINDEX \"{}\";", lql_path(&out)),
    );
    let carried = out.join(DOWN_WEIGHTS_BIN);
    assert!(!std::fs::symlink_metadata(&carried).unwrap().is_symlink());
    assert_eq!(
        std::fs::read(&carried).unwrap(),
        std::fs::read(&down).unwrap()
    );
}
