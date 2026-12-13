//! QLM-VINDEX-003 stage D: the acquired `arithmetic.abs_diff`, unrolled from its
//! stored nodes into the dataflow form, against native qlm's own results.
//! This is a different definition from the acquired program; it is not the
//! acquired program migrated. Needs native's results, so it is ignored by
//! default:
//!
//! ```text
//! LARQL_ABS_DIFF_NATIVE=.../native.json cargo test -p larql-program --test abs_diff -- --ignored
//! ```
//!
//! The stored program: node 0 `r0 = r1 - r2`, then below zero to node 1,
//! otherwise halt; node 1 `r2 = r0 + r1`, then node 0. Each node is written
//! once per time it can run, and a write is applied only on the path that
//! reaches it: `new = g * computed + (1 - g) * old`, with the guard applied to
//! each term, so a node that is not reached computes nothing that can
//! overflow.

use std::collections::BTreeMap;
use std::sync::Arc;

use larql_program::ir::Declaration;
use larql_program::kernel::Kernels;
use larql_program::{admit, Budget, Limits, Machine, Tensor};
use serde_json::{json, Value as Json};

const LIMITS: Limits = Limits {
    elements: 1 << 10,
    statements: 1_000,
    depth: 4,
};
const BUDGET: Budget = Budget {
    work_per_step: 1 << 10,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Variant {
    Nodes,
    MaxMinusMin,
    GuardDropped,
    BelowOrEqual,
}

fn st(out: &str, op: Json, args: &[&str]) -> Json {
    let mut v = op;
    if !out.is_empty() {
        v["let"] = json!([out]);
    }
    v["in"] = json!(args);
    v
}

fn konst(value: i64) -> Json {
    json!({ "op": "const", "dtype": "i64", "value": value.to_string() })
}

fn o(name: &str) -> Json {
    json!({ "op": name })
}

/// 1 where `x` is at or above `from`, else 0: one edge, `from - 1`.
fn at_least(from: i64) -> Json {
    json!({ "op": "bucket", "edges": [from - 1] })
}

fn program(variant: Variant) -> Declaration {
    let take = || json!({ "op": "take", "axis": 0 });
    let mut body = vec![
        st("zero", konst(0), &[]),
        st("one", konst(1), &[]),
        st("a", take(), &["@args", "zero"]),
        st("b", take(), &["@args", "one"]),
    ];
    // node 0, first time: r0 = r1 - r2, compare with r3 = 0
    body.push(st("d", o("sub"), &["a", "b"]));
    if variant == Variant::MaxMinusMin {
        // a different mechanism with the same values on most inputs
        body.extend([
            st("g", at_least(0), &["d"]),
            st("ng", o("sub"), &["one", "g"]),
            st("ga", o("mul"), &["g", "a"]),
            st("nb", o("mul"), &["ng", "b"]),
            st("hi", o("add"), &["ga", "nb"]),
            st("gb", o("mul"), &["g", "b"]),
            st("na", o("mul"), &["ng", "a"]),
            st("lo", o("add"), &["gb", "na"]),
            st("out", o("sub"), &["hi", "lo"]),
        ]);
        return declaration(body);
    }
    // the edge for "go on to node 1": below zero, or (control) at or below zero
    let stop_from = if variant == Variant::BelowOrEqual {
        1
    } else {
        0
    };
    match variant {
        Variant::GuardDropped => body.push(st("r1", konst(1), &[])),
        _ => body.extend([
            st("halt", at_least(stop_from), &["d"]),
            st("r1", o("sub"), &["one", "halt"]),
        ]),
    }
    // node 1, reached when r1 = 1: r2 = r0 + r1, otherwise r2 stays b
    body.extend([
        st("t1", o("mul"), &["r1", "d"]),
        st("t2", o("mul"), &["r1", "a"]),
        st("kept", o("sub"), &["one", "r1"]),
        st("t3", o("mul"), &["kept", "b"]),
        st("sum", o("add"), &["t1", "t2"]),
        st("b1", o("add"), &["sum", "t3"]),
        // node 0, second time (when not reached, this is r1 - r2 again: d)
        st("d2", o("sub"), &["a", "b1"]),
        // a third time would be needed below the edge: refuse, by an index out of range
        st("done", at_least(stop_from), &["d2"]),
        st("third", o("sub"), &["one", "done"]),
        st("only", json!({ "op": "reshape", "shape": [1] }), &["zero"]),
        st("check", take(), &["only", "third"]),
        st("out", o("add"), &["d2", "check"]),
    ]);
    declaration(body)
}

fn declaration(body: Vec<Json>) -> Declaration {
    serde_json::from_value(json!({
        "program": {
            "regions": {},
            "definitions": {},
            "entries": {
                // the form needs a step entry; this one takes only 0, and is not used here
                "begin": { "body": body.clone(), "returns": ["out"] },
                "step": { "input": { "name": "unused", "below": 1 }, "body": body, "returns": ["out"] },
            },
        },
        "numerics": { "order": "ascending", "authority": "native qlm 9b21fdd, call_operation",
                      "tolerance": "0", "class": "exact" },
        "operands": { "args": { "dtype": "i64", "shape": [2] } },
        "carried": {},
    }))
    .expect("a declaration")
}

/// The program's answer, or why it refused.
fn run(variant: Variant, a: i64, b: i64) -> Result<i64, String> {
    let admitted = admit(program(variant), LIMITS).map_err(|e| e.to_string())?;
    let kernels = Kernels::none();
    let args = Arc::new(Tensor::i64s(&[2], vec![a, b]).unwrap());
    let operands = BTreeMap::from([("args".to_string(), args)]);
    let mut machine = Machine::new(&admitted, operands, &kernels, BUDGET).unwrap();
    let before = machine.state().clone();
    match machine.feed(None) {
        Ok(out) => Ok(out[0].as_i64().unwrap()[0]),
        Err(e) => {
            assert_eq!(&before, machine.state(), "a refusal changed the state");
            Err(e.to_string())
        }
    }
}

struct Row {
    a: i64,
    b: i64,
    native: Option<i128>,
    fits: bool,
    reading: i128,
    steps: Option<u64>,
}

fn big(v: &Json) -> Option<i128> {
    v.as_i64()
        .map(i128::from)
        .or_else(|| v.as_u64().map(i128::from))
}

fn rows() -> Vec<Row> {
    let path = std::env::var("LARQL_ABS_DIFF_NATIVE").expect("set LARQL_ABS_DIFF_NATIVE");
    let native: Json = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    println!("native engine {}", native["engine"]);
    native["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| Row {
            a: r["a"].as_i64().unwrap(),
            b: r["b"].as_i64().unwrap(),
            native: big(&r["native"]),
            fits: r["fits"].as_bool().unwrap(),
            reading: big(&r["reading"]).unwrap(),
            steps: r["steps"].as_u64(),
        })
        .collect()
}

/// (D1 right, D1 wrong, D2 refused as required, D2 answered).
fn score(variant: Variant, rows: &[Row]) -> (usize, usize, usize, usize) {
    let mut s = (0, 0, 0, 0);
    for r in rows {
        let got = run(variant, r.a, r.b);
        if r.fits {
            let native = r.native.expect("native answers where every value fits");
            match got {
                Ok(v) if i128::from(v) == native => s.0 += 1,
                _ => s.1 += 1,
            }
        } else if got.is_err() {
            s.2 += 1
        } else {
            s.3 += 1
        }
    }
    s
}

#[test]
#[ignore = "needs native qlm's results"]
fn abs_diff_stage_d() {
    let rows = rows();
    // D3
    let agree = rows
        .iter()
        .filter(|r| r.native.is_some())
        .all(|r| r.native == Some(r.reading));
    let third = rows
        .iter()
        .filter(|r| r.fits)
        .filter(|r| run(Variant::Nodes, r.a, r.b).is_err_and(|e| e.contains("outside")))
        .count();
    println!(
        "D3: reading agrees with native wherever native answers: {agree}; third pass reached: {third}"
    );
    let steps: BTreeMap<u64, usize> =
        rows.iter()
            .filter_map(|r| r.steps)
            .fold(BTreeMap::new(), |mut m, s| {
                *m.entry(s).or_default() += 1;
                m
            });
    println!(
        "native steps per pair: {steps:?}; the unrolled program always runs both nodes' arithmetic"
    );

    let (right, wrong, refused, answered) = score(Variant::Nodes, &rows);
    println!(
        "D1: {right} right, {wrong} wrong of {}. D2: {refused} refused as required, {answered} answered of {}",
        right + wrong,
        refused + answered
    );
    let mut controls = Vec::new();
    for variant in [
        Variant::MaxMinusMin,
        Variant::GuardDropped,
        Variant::BelowOrEqual,
    ] {
        let s = score(variant, &rows);
        println!(
            "D4 {variant:?}: D1 {} right {} wrong; D2 {} refused {} answered",
            s.0, s.1, s.2, s.3
        );
        controls.push((variant, s.1 > 0 || s.3 > 0));
    }
    let a = admit(program(Variant::Nodes), LIMITS).unwrap();
    println!("program id {}", a.program_id());

    assert!(agree && third == 0, "D3");
    assert_eq!(wrong, 0, "D1");
    assert_eq!(answered, 0, "D2");
    for (variant, failed) in controls {
        assert!(failed, "D4: {variant:?} passed D1 and D2");
    }
}
