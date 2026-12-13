//! A weight edit leaves `index.json` as it was, apart from the edited weights'
//! digests and the ledger pointer. The independent verifier refuses any other
//! difference (`check_index` in `contracts/weight_patches_v4.py`), so an edit
//! of a container without a graph digest must not add one.

use std::path::PathBuf;

use serde_json::Value;

use crate::support::*;

const DIGEST: &str = "system_graph_sha256";
const LEDGER_POINTER: &str = "weight_patches";
const REPRESENTATIONS: &str = "representations";

fn index(container: &std::path::Path) -> Value {
    serde_json::from_slice(&std::fs::read(container.join("index.json")).unwrap()).unwrap()
}

fn compile_an_edit(fx: &Fixture) -> PathBuf {
    let out = fx.path("compiled.vindex3");
    let mut session = session_on(&fx.container);
    run(&mut session, &update(&COLS, DELTA));
    run(
        &mut session,
        &format!("COMPILE CURRENT INTO VINDEX \"{}\";", q(&out)),
    );
    out
}

/// The two indexes without what an edit may change at the top level.
fn unchanged_part(mut index: Value) -> Value {
    let fields = index.as_object_mut().unwrap();
    fields.remove(LEDGER_POINTER);
    fields.remove(REPRESENTATIONS);
    index
}

fn assert_only_the_edit_shows(fx: &Fixture) {
    let before = index(&fx.container);
    let after = index(&compile_an_edit(fx));
    assert!(after.get(LEDGER_POINTER).is_some(), "the edit compiled");
    assert_ne!(after[REPRESENTATIONS], before[REPRESENTATIONS]);
    assert_eq!(unchanged_part(after), unchanged_part(before));
}

#[test]
fn an_edit_of_a_container_without_a_digest_adds_none() {
    let fx = Fixture::without_graph_digest();
    assert!(index(&fx.container).get(DIGEST).is_none());
    assert_only_the_edit_shows(&fx);
}

#[test]
fn an_edit_of_a_container_with_a_digest_keeps_it() {
    let fx = Fixture::new();
    assert!(index(&fx.container)[DIGEST].is_string());
    assert_only_the_edit_shows(&fx);
}
