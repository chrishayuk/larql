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

/// Identity is of the parsed, canonical program, not of the source bytes: a
/// statement written without `let` and one written with `"let": []` are the
/// same statement (QLM-VINDEX-003 stage H, H2), in an entry and in a
/// definition. Key order and spacing do not matter either.
#[test]
fn an_omitted_and_an_empty_let_are_one_program() {
    let program = |explicit: bool| {
        let mut write = json!({"op": "write", "region": "m", "in": ["r1"]});
        let mut inner = json!({"op": "map", "func": "exp", "let": ["b"], "in": ["a"]});
        if explicit {
            write["let"] = json!([]);
            inner = json!({"in": ["a"], "let": ["b"], "func": "exp", "op": "map"});
        }
        let mut p = declaration(
            vec![
                s("r", json!({"op": "cast", "to": "f64"}), "x"),
                s("e", call("f"), "r"),
                s("r1", json!({"op": "reshape", "shape": [1]}), "e"),
                write,
                s("y", json!({"op": "read", "region": "m"}), ""),
            ],
            json!({"f": {"params": ["a"], "body": [inner], "returns": ["b"]}}),
            json!({}),
        );
        p["program"]["regions"] = json!({"m": {"dtype": "f64", "shape": [1], "growth": "fixed", "init": "zeros", "reset": "sequence"}});
        p
    };
    let (omitted, empty) = (program(false), program(true));
    assert_ne!(
        omitted.to_string(),
        empty.to_string(),
        "the source bytes differ"
    );
    let (a, b) = (admitted(&omitted), admitted(&empty));
    assert_eq!(a.program_id(), b.program_id());
    assert_eq!(a.definition_ids(), b.definition_ids());
}
