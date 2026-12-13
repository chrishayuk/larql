//! `write_at`: rows of a fixed region replaced at indices, with a stated
//! conflict policy, checked before anything changes.
mod common;
use common::*;
use larql_program::kernel::Kernels;
use larql_program::{Machine, ProgramError, Tensor};
use serde_json::{json, Value as Json};

/// A region of four rows of two. Input x picks the case from operand tables:
/// rows `at[x]` (three of them) get values `v[x]`. Returns the region after.
fn program(conflict: &str) -> Json {
    let mut p = declaration(
        vec![
            s("rows", json!({"op": "take", "axis": 0}), "@at x"),
            s("vals", json!({"op": "take", "axis": 0}), "@v x"),
            s(
                "",
                json!({"op": "write_at", "region": "m", "conflict": conflict}),
                "rows vals",
            ),
            s("y", json!({"op": "read", "region": "m"}), ""),
        ],
        json!({}),
        json!({"at": {"dtype": "i64", "shape": [4, 3]}, "v": {"dtype": "f64", "shape": [4, 3, 2]}}),
    );
    p["program"]["regions"] = json!({"m": {"dtype": "f64", "shape": [4, 2], "growth": "fixed", "init": "zeros", "reset": "sequence"}});
    p
}

fn operands() -> std::collections::BTreeMap<String, larql_program::Value> {
    // case 0: rows 1, 3, 1 (row 1 twice); case 1: rows 0, 2, 3; case 2: row 4 is outside; case 3: row -1
    let at = vec![1, 3, 1, 0, 2, 3, 0, 4, 1, 2, -1, 0];
    let v = (0..24).map(|i| f64::from(i) + 0.5).collect();
    bound([
        ("at", Tensor::i64s(&[4, 3], at).unwrap()),
        ("v", Tensor::f64s(&[4, 3, 2], v).unwrap()),
    ])
}

fn feed(m: &mut Machine<'_>, x: usize) -> Result<Vec<f64>, ProgramError> {
    Ok(m.feed(Some(x))?[0].as_f64().unwrap().to_vec())
}

#[test]
fn rows_are_written_in_order_and_the_last_one_named_wins() {
    let a = admitted(&program("last"));
    let k = Kernels::none();
    let mut m = Machine::new(&a, operands(), &k, BUDGET).unwrap();
    // case 0 writes row 1 with (0.5, 1.5), row 3 with (2.5, 3.5), then row 1 with (4.5, 5.5)
    assert_eq!(
        feed(&mut m, 0).unwrap(),
        [0.0, 0.0, 4.5, 5.5, 0.0, 0.0, 2.5, 3.5]
    );
    // case 1 writes rows 0, 2 and 3; row 1 keeps what it held
    assert_eq!(
        feed(&mut m, 1).unwrap(),
        [6.5, 7.5, 4.5, 5.5, 8.5, 9.5, 10.5, 11.5]
    );
}

#[test]
fn a_row_named_twice_is_refused_under_refuse_and_nothing_changes() {
    let a = admitted(&program("refuse"));
    let k = Kernels::none();
    let mut m = Machine::new(&a, operands(), &k, BUDGET).unwrap();
    let e = feed(&mut m, 0).unwrap_err();
    assert!(
        matches!(e, ProgramError::Step(_)) && e.to_string().contains("named twice"),
        "{e}"
    );
    assert_eq!(
        feed(&mut m, 1).unwrap(),
        [6.5, 7.5, 0.0, 0.0, 8.5, 9.5, 10.5, 11.5]
    );
}

#[test]
fn an_index_outside_the_region_refuses_the_step_before_any_row_is_written() {
    for conflict in ["last", "refuse"] {
        let a = admitted(&program(conflict));
        let k = Kernels::none();
        let mut m = Machine::new(&a, operands(), &k, BUDGET).unwrap();
        let before = m.state().clone();
        for case in [2, 3] {
            // case 2 names row 0 (in range) before row 4: row 0 must not be written either
            let e = feed(&mut m, case).unwrap_err();
            assert!(
                e.to_string().contains("outside 0..4"),
                "{conflict} {case}: {e}"
            );
            assert_eq!(&before, m.state());
        }
    }
}

#[test]
fn no_rows_is_no_change() {
    let mut p = program("last");
    p["program"]["entries"]["step"]["body"] = json!([
        s("all", json!({"op": "take", "axis": 0}), "@at x"),
        s(
            "none",
            json!({"op": "slice", "axis": 0, "from": 0, "to": 0}),
            "all"
        ),
        s("vals", json!({"op": "take", "axis": 0}), "@v x"),
        s(
            "nv",
            json!({"op": "slice", "axis": 0, "from": 0, "to": 0}),
            "vals"
        ),
        s(
            "",
            json!({"op": "write_at", "region": "m", "conflict": "last"}),
            "none nv"
        ),
        s("y", json!({"op": "read", "region": "m"}), ""),
    ]);
    let a = admitted(&p);
    let k = Kernels::none();
    let mut m = Machine::new(&a, operands(), &k, BUDGET).unwrap();
    assert_eq!(feed(&mut m, 2).unwrap(), [0.0; 8]);
}

#[test]
fn admission_refuses_growing_regions_real_indices_and_other_rows() {
    let mut p = program("last");
    p["program"]["regions"]["m"]["growth"] = json!("append");
    p["program"]["regions"]["m"]["init"] = json!("empty");
    p["program"]["regions"]["m"]["shape"] = json!([2]);
    assert!(refusal(&p).contains("fixed region"), "{}", refusal(&p));

    let mut p = program("last");
    p["operands"]["at"]["dtype"] = json!("f64");
    assert!(refusal(&p).contains("list of integers"), "{}", refusal(&p));

    let mut p = program("last");
    p["program"]["regions"]["m"]["shape"] = json!([4, 3]);
    assert!(
        refusal(&p).contains("another type of row"),
        "{}",
        refusal(&p)
    );

    let mut p = program("last");
    p["program"]["regions"]["m"]["dtype"] = json!("f32");
    assert!(
        refusal(&p).contains("another type of row"),
        "{}",
        refusal(&p)
    );

    let mut p = program("first");
    p["program"]["regions"]["m"]["dtype"] = json!("f64");
    assert!(refusal(&p).contains("unknown variant"), "{}", refusal(&p));
}

#[test]
fn the_conflict_policy_is_part_of_the_programs_identity() {
    let (last, refuse) = (admitted(&program("last")), admitted(&program("refuse")));
    assert_ne!(last.program_id(), refuse.program_id());
    assert_eq!(last.program_id(), admitted(&program("last")).program_id());
}
