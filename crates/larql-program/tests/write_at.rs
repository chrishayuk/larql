//! `write_at`: rows of a fixed region replaced at indices, with a stated
//! conflict policy, checked before anything changes.
mod common;
use common::*;
use larql_program::kernel::Kernels;
use larql_program::{Budget, Machine, ProgramError, Tensor};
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
        matches!(e, ProgramError::Outcome { .. })
            && e.cause() == Some("named twice")
            && e.to_string().contains("row 1 of region m named twice"),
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
                e.to_string().contains("outside 0..4") && e.cause() == Some("outside domain"),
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

#[test]
fn each_write_is_recorded_without_values_and_changed_rows_are_counted_apart() {
    let a = admitted(&program("last"));
    let k = Kernels::none();
    let mut m = Machine::new(&a, operands(), &k, BUDGET).unwrap();
    feed(&mut m, 0).unwrap();
    let w = &m.writes()[0];
    // rows 1, 3, 1: three named, two distinct, both changed from zero;
    // the region (4 × 2) is copied once because the state before is kept
    assert_eq!(
        (
            w.named,
            w.distinct,
            w.changed,
            w.logical_cost,
            w.copied,
            w.refused
        ),
        (3, 2, 2, 6, 8, None)
    );
    assert_eq!(w.region, "m");

    // rows that already hold the values written are addressed, not changed
    let mut p = program("last");
    p["program"]["entries"]["step"]["body"] = json!([
        s("rows", json!({"op": "take", "axis": 0}), "@at x"),
        s("vals", json!({"op": "take", "axis": 0}), "@v x"),
        s(
            "",
            json!({"op": "write_at", "region": "m", "conflict": "last"}),
            "rows vals"
        ),
        s(
            "",
            json!({"op": "write_at", "region": "m", "conflict": "last"}),
            "rows vals"
        ),
        s("y", json!({"op": "read", "region": "m"}), ""),
    ]);
    let a = admitted(&p);
    let mut m = Machine::new(&a, operands(), &k, BUDGET).unwrap();
    feed(&mut m, 1).unwrap();
    let (first, second) = (&m.writes()[0], &m.writes()[1]);
    assert_eq!((first.distinct, first.changed, first.copied), (3, 3, 8));
    // the same logical cost, though the second copies nothing
    assert_eq!((second.distinct, second.changed, second.copied), (3, 0, 0));
    assert_eq!(first.logical_cost, second.logical_cost);
}

#[test]
fn a_refused_write_is_recorded_with_its_cause() {
    let a = admitted(&program("refuse"));
    let k = Kernels::none();
    let mut m = Machine::new(&a, operands(), &k, BUDGET).unwrap();
    feed(&mut m, 0).unwrap_err();
    let w = &m.writes()[0];
    assert_eq!(
        (w.named, w.distinct, w.changed, w.logical_cost, w.refused),
        (3, 2, 0, 0, Some("named twice"))
    );
    feed(&mut m, 2).unwrap_err();
    assert_eq!(m.writes()[0].refused, Some("outside domain"));
}

/// Two regions, `a` then `b`: `a` gets rows 0 and 1 of `@v x`, `b` gets the
/// rows `@at x` names. A slot's value and time are written this way.
fn two_regions() -> Json {
    let mut p = program("refuse");
    p["program"]["entries"]["step"]["body"] = json!([
        s("vals", json!({"op": "take", "axis": 0}), "@v x"),
        s(
            "two",
            json!({"op": "slice", "axis": 0, "from": 0, "to": 2}),
            "vals"
        ),
        s(
            "",
            json!({"op": "write_at", "region": "a", "conflict": "refuse"}),
            "@ab two"
        ),
        s("rows", json!({"op": "take", "axis": 0}), "@at x"),
        s(
            "",
            json!({"op": "write_at", "region": "b", "conflict": "refuse"}),
            "rows vals"
        ),
        s("y", json!({"op": "read", "region": "a"}), ""),
        s("z", json!({"op": "read", "region": "b"}), ""),
    ]);
    p["program"]["entries"]["step"]["returns"] = json!(["y", "z"]);
    p["operands"]["ab"] = json!({"dtype": "i64", "shape": [2]});
    let region = json!({"dtype": "f64", "shape": [4, 2], "growth": "fixed", "init": "zeros", "reset": "sequence"});
    p["program"]["regions"] = json!({"a": region, "b": region});
    p
}

fn two_operands() -> std::collections::BTreeMap<String, larql_program::Value> {
    let mut o = operands();
    o.extend(bound([("ab", Tensor::i64s(&[2], vec![0, 1]).unwrap())]));
    o
}

#[test]
fn a_refusal_in_a_later_write_undoes_the_earlier_write_to_another_region() {
    let a = admitted(&two_regions());
    let k = Kernels::none();
    let mut m = Machine::new(&a, two_operands(), &k, BUDGET).unwrap();
    let before = m.state().clone();
    for (case, cause) in [
        (0, "named twice"),
        (2, "outside domain"),
        (3, "outside domain"),
    ] {
        let e = feed(&mut m, case).unwrap_err();
        assert_eq!(e.cause(), Some(cause), "{case}: {e}");
        // region a was written and is undone with b
        assert_eq!(m.writes()[0].refused, None);
        assert_eq!(m.writes()[0].changed, 2);
        assert_eq!(m.writes()[1].refused, Some(cause));
        assert_eq!(&before, m.state(), "{case}");
    }
    // and a good step then writes both
    assert_eq!(
        feed(&mut m, 1).unwrap(),
        [6.5, 7.5, 8.5, 9.5, 0.0, 0.0, 0.0, 0.0]
    );
    assert_ne!(&before, m.state());
}

#[test]
fn a_spent_budget_refuses_the_step_as_exhausted_and_undoes_every_region() {
    let a = admitted(&two_regions());
    let k = Kernels::none();
    // the work of case 1: take 6, slice 6 (its input), write a 4, take 3, write b 6
    let need = 6 + 6 + 4 + 3 + 6;
    let mut m = Machine::new(
        &a,
        two_operands(),
        &k,
        Budget {
            work_per_step: need,
        },
    )
    .unwrap();
    feed(&mut m, 1).unwrap();
    assert_eq!(
        m.writes()
            .iter()
            .map(|w| w.logical_cost)
            .collect::<Vec<_>>(),
        [4, 6]
    );

    let mut m = Machine::new(
        &a,
        two_operands(),
        &k,
        Budget {
            work_per_step: need - 1,
        },
    )
    .unwrap();
    let before = m.state().clone();
    let e = feed(&mut m, 1).unwrap_err();
    assert!(
        matches!(e, ProgramError::Limit(_)) && e.cause() == Some("exhausted"),
        "{e}"
    );
    assert_eq!(m.writes()[0].refused, None);
    assert_eq!(m.writes()[1].refused, Some("exhausted"));
    assert_eq!(m.writes()[1].logical_cost, 0);
    assert_eq!(&before, m.state());
}
