//! I1: a definition's id covers what it calls.
mod common;
use common::*;
use larql_program::admit;
use serde_json::{json, Value as Json};

fn nested(deepest: &str, name: &str) -> Json {
    declaration(
        vec![
            s("r", json!({"op": "cast", "to": "f64"}), "x"),
            s("y", call("outer"), "r"),
        ],
        json!({
            "outer": define("a", vec![s("b", call("middle"), "a")], "b"),
            "middle": define("a", vec![s("b", call(name), "a")], "b"),
            name: define("a", vec![s("b", json!({"op": "map", "func": deepest}), "a")], "b"),
        }),
        json!({}),
    )
}

#[test]
fn a_change_at_any_depth_changes_every_caller() {
    let (a, b) = (
        admitted(&nested("exp", "inner")),
        admitted(&nested("neg", "inner")),
    );
    for d in ["outer", "middle", "inner"] {
        assert_ne!(a.definition_ids()[d], b.definition_ids()[d], "{d}");
    }
    assert_ne!(a.program_id(), b.program_id());
}

#[test]
fn a_new_name_for_the_same_body_changes_no_definition_id() {
    let (a, b) = (
        admitted(&nested("exp", "inner")),
        admitted(&nested("exp", "other")),
    );
    assert_eq!(a.definition_ids()["inner"], b.definition_ids()["other"]);
    assert_eq!(a.definition_ids()["outer"], b.definition_ids()["outer"]);
    // the program as written did change
    assert_ne!(a.program_id(), b.program_id());
}

#[test]
fn a_label_is_not_part_of_the_meaning() {
    let mut labelled = nested("exp", "inner");
    labelled["program"]["definitions"]["outer"]["body"][0]["as"] = json!("seen_as");
    let (a, b) = (admitted(&nested("exp", "inner")), admitted(&labelled));
    assert_eq!(a.definition_ids(), b.definition_ids());
}

#[test]
fn a_cycle_is_refused_before_anything_is_expanded() {
    let mut p = nested("exp", "inner");
    p["program"]["definitions"]["inner"]["body"] = json!([s("b", call("outer"), "a")]);
    assert!(refusal(&p).contains("cycle"), "{}", refusal(&p));
    assert!(admit(parse(&p).unwrap(), LIMITS).is_err());
}
