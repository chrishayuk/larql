//! X5, I2 and I3: failure, budgets, kernels, counterfactuals, continuations.
mod common;
use std::sync::Arc;

use common::*;
use larql_program::continuation::{load, save};
use larql_program::ir::Class;
use larql_program::kernel::{Kernel, Kernels, Ran};
use larql_program::run::Override;
use larql_program::{Admitted, Machine, ProgramError, Tensor, Value};
use serde_json::{json, Value as Json};

/// Appends the input, writes a running total, then divides 100 rows by what is
/// left: the last operation, a lookup, fails for inputs of 90 and above.
fn counter() -> Admitted {
    let mut p = declaration(
        vec![
            s("", json!({"op": "append", "region": "seen"}), "x"),
            s("all", json!({"op": "read", "region": "seen"}), ""),
            s("old", json!({"op": "read", "region": "total"}), ""),
            s("r", json!({"op": "cast", "to": "f64"}), "x"),
            s("new", op("add"), "old r"),
            s("", json!({"op": "write", "region": "total"}), "new"),
            s("d", call("double"), "new"),
            s("n", op("length"), "all"),
            s("c", json!({"op": "cast", "to": "f64"}), "n"),
            s("row", json!({"op": "take", "axis": 0}), "@table x"),
            s("dc", op("add"), "d c"),
            s("y", op("add"), "dc row"),
        ],
        json!({"double": define("a", vec![s("b", op("add"), "a a")], "b")}),
        json!({"table": {"dtype": "f64", "shape": [90]}}),
    );
    p["program"]["regions"] = json!({
        "seen": {"dtype": "i64", "shape": [], "growth": "append", "init": "empty",
                 "reset": "sequence", "limit": 5},
        "total": {"dtype": "f64", "shape": [], "growth": "fixed", "init": "zeros",
                  "reset": "sequence"},
    });
    p["program"]["observe"] = json!({"total": "new"});
    admitted(&p)
}

fn table() -> std::collections::BTreeMap<String, Value> {
    let rows = (0..90).map(|i| f64::from(i) / 7.0).collect();
    bound([("table", Tensor::f64s(&[90], rows).unwrap())])
}

fn run(m: &mut Machine<'_>, x: usize) -> f64 {
    m.feed(Some(x)).unwrap()[0].as_f64().unwrap()[0]
}

#[test]
fn a_failure_at_the_last_operation_leaves_no_trace() {
    let (a, none) = (counter(), Kernels::none());
    let mut clean = Machine::new(&a, table(), &none, BUDGET).unwrap();
    let mut failed = Machine::new(&a, table(), &none, BUDGET).unwrap();
    for x in [3, 5, 8] {
        for _ in 0..2 {
            let e = failed.feed(Some(95)).unwrap_err();
            assert!(matches!(e, ProgramError::Step(_)), "{e}");
            assert!(failed.observed().is_empty());
        }
        assert_eq!(run(&mut clean, x).to_bits(), run(&mut failed, x).to_bits());
        assert_eq!(save(&clean, "m"), save(&failed, "m"));
    }
    assert!(failed.feed(Some(100)).is_err());
    assert!(failed.feed(None).is_err());
}

#[test]
fn limits_and_budgets_stop_a_step_and_leave_the_state() {
    let (a, none) = (counter(), Kernels::none());
    let mut m = Machine::new(&a, table(), &none, BUDGET).unwrap();
    for x in 0..5 {
        run(&mut m, x);
    }
    let before = m.state().clone();
    let e = m.feed(Some(1)).unwrap_err();
    assert!(is_limit(&e) && e.to_string().contains("limit of 5"), "{e}");
    assert_eq!((&before, 5), (m.state(), m.steps()));

    let small = larql_program::Budget { work_per_step: 8 };
    let mut m = Machine::new(&a, table(), &none, small).unwrap();
    assert!(is_limit(&m.feed(Some(1)).unwrap_err()));
    assert_eq!(m.steps(), 0);
}

#[test]
fn operands_must_be_the_declared_ones() {
    let (a, none) = (counter(), Kernels::none());
    let why = |o| {
        Machine::new(&a, o, &none, BUDGET)
            .err()
            .unwrap()
            .to_string()
    };
    assert!(why(Default::default()).contains("missing"));
    let narrow = bound([("table", Tensor::f32s(&[90], vec![0.0; 90]).unwrap())]);
    assert!(why(narrow).contains("not the declared"));
    let short = bound([("table", Tensor::f64s(&[89], vec![0.0; 89]).unwrap())]);
    assert!(why(short).contains("not the declared"));
}

struct Double {
    definition: String,
    class: Class,
    below: f64,
}

impl Kernel for Double {
    fn name(&self) -> &str {
        "times-two"
    }
    fn revision(&self) -> u32 {
        3
    }
    fn definition(&self) -> &str {
        &self.definition
    }
    fn class(&self) -> Class {
        self.class
    }
    fn applies(&self, a: &[Value]) -> Result<(), String> {
        match a[0].as_f64() {
            Ok([x]) if *x < self.below => Ok(()),
            _ => Err("its input is too large".into()),
        }
    }
    fn run(&self, a: &[Value]) -> Result<Vec<Value>, ProgramError> {
        let x = a[0].as_f64()?[0];
        Ok(vec![Arc::new(Tensor::f64s(&[], vec![2.0 * x])?)])
    }
}

fn with_double(definition: &str, class: Class, below: f64, floor: Class) -> Kernels {
    let mut k = Kernels::at_least(floor);
    let definition = definition.to_string();
    k.add(Box::new(Double {
        definition,
        class,
        below,
    }))
    .unwrap();
    k
}

#[test]
fn a_kernel_runs_only_when_meaning_operands_and_class_all_match() {
    let a = counter();
    let id = a.definition_ids()["double"].clone();
    let how = |kernels: &Kernels| {
        let mut m = Machine::new(&a, table(), kernels, BUDGET).unwrap();
        let y = run(&mut m, 4);
        let ran = m.ran()["double"].keys().next().unwrap().clone();
        (y, ran)
    };
    let (y, ran) = how(&with_double(&id, Class::Exact, 100.0, Class::Exact));
    assert_eq!(ran, Ran::Kernel("times-two/3".into()));
    for (kernels, why) in [
        (
            with_double("another", Class::Exact, 100.0, Class::Exact),
            "no kernel",
        ),
        (
            with_double(&id, Class::Exact, 1.0, Class::Exact),
            "too large",
        ),
        (
            with_double(&id, Class::Empirical, 100.0, Class::Exact),
            "Empirical, not Exact",
        ),
        (Kernels::none(), "no kernel"),
    ] {
        let (other, ran) = how(&kernels);
        assert_eq!(y.to_bits(), other.to_bits());
        let Ran::Interpreted(reason) = ran else {
            panic!("{why}: a kernel ran")
        };
        assert!(reason.contains(why), "{reason}");
    }
    let mut twice = with_double(&id, Class::Exact, 1.0, Class::Exact);
    let second = Double {
        definition: id,
        class: Class::Exact,
        below: 1.0,
    };
    assert!(twice.add(Box::new(second)).is_err());
}

#[test]
fn a_counterfactual_replaces_one_value_at_one_step_and_fires_once() {
    let (a, none) = (counter(), Kernels::none());
    let mut plain = Machine::new(&a, table(), &none, BUDGET).unwrap();
    let mut other = Machine::new(&a, table(), &none, BUDGET).unwrap();
    let replace = |path: &str, v: Tensor| Override {
        step: 1,
        path: path.into(),
        value: Arc::new(v),
    };
    other.overrides = vec![replace(
        "double/b",
        Tensor::f64s(&[], vec![1000.0]).unwrap(),
    )];
    assert_eq!(run(&mut plain, 2), run(&mut other, 2));
    assert!(run(&mut other, 2) > 900.0 + run(&mut plain, 2));
    assert_eq!(other.fired, 1);
    other.reset().unwrap();
    other.overrides = vec![replace("new", Tensor::i64s(&[], vec![1]).unwrap())];
    run(&mut other, 2);
    assert!(other
        .feed(Some(2))
        .unwrap_err()
        .to_string()
        .contains("another type"));
    assert_eq!((other.steps(), other.fired), (1, 0));
}

/// How many are kept is known only at run time, so a counterfactual may keep
/// another number. What the program fixes, it may not change.
#[test]
fn an_override_may_change_only_an_extent_the_run_decides() {
    let body = vec![
        s("row", json!({"op": "take", "axis": 0}), "@t x"),
        s(
            "kept",
            json!({"op": "select", "keep": "finite", "ties": "lowest_index"}),
            "row",
        ),
        s("v", json!({"op": "take", "axis": 0}), "row kept"),
        s("y", json!({"op": "reduce", "func": "sum"}), "v"),
    ];
    let a = admitted(&declaration(
        body,
        json!({}),
        json!({"t": {"dtype": "f64", "shape": [1, 3]}}),
    ));
    let t = Tensor::f64s(&[1, 3], vec![1.0, 2.0, 4.0]).unwrap();
    let none = Kernels::none();
    let mut m = Machine::new(&a, bound([("t", t)]), &none, BUDGET).unwrap();
    let mut with = |path: &str, v: Tensor| {
        m.reset().unwrap();
        let path = path.into();
        m.overrides = vec![Override {
            step: 0,
            path,
            value: Arc::new(v),
        }];
        m.feed(Some(0)).map(|out| out[0].as_f64().unwrap()[0])
    };
    assert_eq!(
        with("kept", Tensor::i64s(&[2], vec![0, 2]).unwrap()).unwrap(),
        5.0
    );
    assert_eq!(
        with("kept", Tensor::i64s(&[0], vec![]).unwrap()).unwrap(),
        0.0
    );
    assert!(with("kept", Tensor::f64s(&[2], vec![0.0, 2.0]).unwrap()).is_err());
    assert!(with("kept", Tensor::i64s(&[2, 1], vec![0, 2]).unwrap()).is_err());
    assert!(with("row", Tensor::f64s(&[2], vec![1.0, 2.0]).unwrap()).is_err());
    // an index past the row is the program's own refusal, not a crash
    assert!(with("kept", Tensor::i64s(&[1], vec![3]).unwrap()).is_err());
}

#[test]
fn a_continuation_resumes_bit_for_bit_and_names_its_model() {
    let (a, none) = (counter(), Kernels::none());
    let fresh = || Machine::new(&a, table(), &none, BUDGET).unwrap();
    let mut whole = fresh();
    run(&mut whole, 3);
    run(&mut whole, 9);
    let saved = save(&whole, "model-a");
    let mut resumed = fresh();
    load(&mut resumed, "model-a", &saved).unwrap();
    assert_eq!(save(&resumed, "model-a"), saved);
    assert_eq!(run(&mut whole, 7).to_bits(), run(&mut resumed, 7).to_bits());

    let mut flipped = saved.clone();
    flipped[saved.len() - 40] ^= 1;
    let signed = |mut b: Vec<u8>| {
        use sha2::{Digest, Sha256};
        let digest = Sha256::digest(&b);
        b.extend(digest);
        b
    };
    let body = &saved[..saved.len() - 32];
    let mut longer = body.to_vec();
    longer.push(0);
    let mut endless = body.to_vec();
    let rows = body.len() - 40; // the row count of `seen`, its first word
    endless[rows..rows + 8].copy_from_slice(&u64::MAX.to_le_bytes());
    for (bytes, model, why) in [
        (flipped, "model-a", "SHA-256"),
        (saved.clone(), "model-b", "another model"),
        (saved[..20].to_vec(), "model-a", "too short"),
        (
            signed(body[..body.len() - 1].to_vec()),
            "model-a",
            "too short",
        ),
        (signed(longer), "model-a", "too long"),
        (signed(endless), "model-a", "continuation"),
        (
            signed(b"something else\n".to_vec()),
            "model-a",
            "another format",
        ),
    ] {
        let mut m = fresh();
        let e = load(&mut m, model, &bytes).unwrap_err().to_string();
        assert!(e.contains(why), "{e} / {why}");
        assert_eq!(m.steps(), 0);
    }
}

#[test]
fn entries_are_chosen_by_input_and_a_region_can_start_from_an_operand() {
    let body = |add: &str| {
        vec![
            s("held", json!({"op": "read", "region": "at"}), ""),
            s("by", lit("f32", add), ""),
            s("y", op("add"), "held by"),
            s("", json!({"op": "write", "region": "at"}), "y"),
        ]
    };
    let entry =
        |input: Json, body: Vec<Json>| json!({"input": input, "body": body, "returns": ["y"]});
    let mut p = declaration(
        vec![],
        json!({}),
        json!({"start": {"dtype": "f32", "shape": [2]}}),
    );
    p["program"]["regions"] = json!({"at": {"dtype": "f32", "shape": [2], "growth": "fixed",
        "init": {"operand": "start"}, "reset": "sequence"}});
    p["program"]["entries"] = json!({
        "begin": entry(Json::Null, body("1")),
        "step": entry(json!({"name": "x", "below": 9}), body("10")),
        "end": entry(json!({"name": "x", "below": 9, "only": 8}),
            vec![s("", json!({"op": "clear", "region": "at"}), ""),
                 s("y", json!({"op": "read", "region": "at"}), "")]),
    });
    let a = admitted(&p);
    let none = Kernels::none();
    let start = bound([("start", Tensor::f32s(&[2], vec![0.5, 1.5]).unwrap())]);
    let mut m = Machine::new(&a, start, &none, BUDGET).unwrap();
    let mut first = |x| m.feed(x).unwrap()[0].as_f32().unwrap()[0];
    assert_eq!(
        [first(None), first(Some(1)), first(Some(8)), first(Some(0))],
        [1.5, 11.5, 0.5, 10.5]
    );
}
