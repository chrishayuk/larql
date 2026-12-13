//! MIX-0 (QLM-VINDEX-004), the plumbing only: one declared program in which
//! a neural computation makes an acquired program's inputs, `invoke` calls
//! it, and its result enters later neural computation.
//!
//! **What this does not show.** The host is a recorded-receipt double, not
//! QLM's executor:
//! - its successes replay native qlm's `abs_diff` (engine 9b21fdd, values and
//!   steps, `fixtures/mix0_native.json`);
//! - its refusals are **synthetic**: the engine has no contract check yet, so
//!   this test applies the draft contract's box [0, 200]² itself, to make the
//!   receipts the check will give. That is a test fixture, not a domain check
//!   in the runtime.
//!
//! The neural weights are synthetic too, written for this fixture: no claim
//! about neural arithmetic.
mod common;
use std::cell::Cell;

use common::*;
use larql_program::kernel::Kernels;
use larql_program::run::Override;
use larql_program::{
    CallBudget, CallLimits, CallOutcome, Capabilities, Machine, ProgramError, Receipt, Signature,
    Tensor,
};
use serde_json::{json, Value as Json};

const PROGRAM: &str = "8335ee1017af3cd926a20b89fcd813feb56dce47b090cb50e700ed53f0b9c416";
const CONTRACT: &str = "76047116a639e34495e02d3ee7e5a63dea5b8cca748397733425f12aba3dee94";
const V: usize = 16;
const D: usize = 8;
const ROWS: usize = 301; // |a - b| for operands from -40 to 260

/// Operand index of each token, for a and for b: a = 20·i − 40.
/// 0..8 inside the box (equal, both orders, the edges); 8, 9 a < 0;
/// 10, 11 b > 200; 12..16 both outside.
const FA: [usize; V] = [2, 3, 7, 12, 2, 5, 4, 9, 0, 1, 5, 12, 0, 15, 1, 14];
const FB: [usize; V] = [2, 7, 3, 2, 12, 5, 9, 4, 5, 12, 13, 15, 14, 1, 13, 14];

fn code(j: usize) -> [f64; 4] {
    [0, 1, 2, 3].map(|b| if j >> b & 1 == 1 { 1.0 } else { -1.0 })
}

/// h = tanh(E[token] · W1) carries a's index in its first four places and
/// b's in the last four, as signs; la = h · Wa then has its unique maximum at
/// a's index (4 tanh 3 against at most 2 tanh 3), and lb at b's.
fn weights(table: f64) -> std::collections::BTreeMap<String, larql_program::Value> {
    let mut e = vec![0.0; V * D];
    for t in 0..V {
        for (k, (x, y)) in code(FA[t]).iter().zip(code(FB[t])).enumerate() {
            e[t * D + k] = 3.0 * x;
            e[t * D + 4 + k] = 3.0 * y;
        }
    }
    let w1: Vec<f64> = (0..D * D)
        .map(|i| if i / D == i % D { 1.0 } else { 0.0 })
        .collect();
    let (mut wa, mut wb) = (vec![0.0; D * V], vec![0.0; D * V]);
    for j in 0..V {
        for (k, c) in code(j).iter().enumerate() {
            wa[k * V + j] = *c;
            wb[(4 + k) * V + j] = *c;
        }
    }
    let r: Vec<f64> = (0..ROWS * D)
        .map(|i| table * ((i * 7 % 13) as f64 / 13.0 - 0.5))
        .collect();
    let wout: Vec<f64> = (0..D * V)
        .map(|i| (i * 5 % 11) as f64 / 11.0 - 0.5)
        .collect();
    bound([
        ("E", Tensor::f64s(&[V, D], e).unwrap()),
        ("W1", Tensor::f64s(&[D, D], w1).unwrap()),
        ("Wa", Tensor::f64s(&[D, V], wa).unwrap()),
        ("Wb", Tensor::f64s(&[D, V], wb).unwrap()),
        ("R", Tensor::f64s(&[ROWS, D], r).unwrap()),
        ("Wout", Tensor::f64s(&[D, V], wout).unwrap()),
    ])
}

/// Neural definitions: `embed` (token to h), `pick` (h and a head to an
/// operand), `head` (h and r to logits).
fn definitions() -> Json {
    json!({
        "embed": define("t e w1", vec![
            s("row", json!({"op": "take", "axis": 0}), "e t"),
            s("pre", json!({"op": "contract", "spec": "i,ij->j"}), "row w1"),
            s("h", json!({"op": "map", "func": "tanh"}), "pre"),
        ], "h"),
        "pick": define("h w", vec![
            s("l", json!({"op": "contract", "spec": "i,ij->j"}), "h w"),
            s("ix", json!({"op": "select", "count": 1, "keep": "finite", "ties": "lowest_index"}), "l"),
            s("zero", lit("i64", "0"), ""),
            s("i", json!({"op": "take", "axis": 0}), "ix zero"),
            s("twenty", lit("i64", "20"), ""),
            s("forty", lit("i64", "40"), ""),
            s("m", op("mul"), "i twenty"),
            s("v", op("sub"), "m forty"),
        ], "v"),
        "head": define("h r w", vec![
            s("x", op("add"), "h r"),
            s("logits", json!({"op": "contract", "spec": "i,ij->j"}), "x w"),
        ], "logits"),
    })
}

/// The mixed program: neural, then `invoke`, then neural.
fn mixed(contract: &str) -> Json {
    let mut p = declaration(
        vec![
            s("h", call("embed"), "x @E @W1"),
            s(
                "a",
                json!({"op": "call", "def": "pick", "as": "pick_a"}),
                "h @Wa",
            ),
            s(
                "b",
                json!({"op": "call", "def": "pick", "as": "pick_b"}),
                "h @Wb",
            ),
            s(
                "d o",
                json!({"op": "invoke", "program": PROGRAM, "contract": contract, "results": 1, "refusal": "empty"}),
                "a b",
            ),
            // R[d] summed over the rows taken: one row on success, none (exactly zero) otherwise
            s("rows", json!({"op": "take", "axis": 0}), "@R d"),
            s("d0", op("sub"), "d d"),
            s("one", lit("i64", "1"), ""),
            s("ones", op("add"), "d0 one"),
            s("onesf", json!({"op": "cast", "to": "f64"}), "ones"),
            s(
                "r",
                json!({"op": "contract", "spec": "i,ij->j"}),
                "onesf rows",
            ),
            s("y", call("head"), "h r @Wout"),
        ],
        definitions(),
        json!({
            "E": {"dtype": "f64", "shape": [V, D]}, "W1": {"dtype": "f64", "shape": [D, D]},
            "Wa": {"dtype": "f64", "shape": [D, V]}, "Wb": {"dtype": "f64", "shape": [D, V]},
            "R": {"dtype": "f64", "shape": [ROWS, D]}, "Wout": {"dtype": "f64", "shape": [D, V]},
        }),
    );
    p["program"]["entries"]["step"]["returns"] = json!(["y", "a", "b", "d", "o"]);
    p
}

/// The same network with no capability: r is zero, unless a counterfactual
/// puts a row of R there.
fn neural_only() -> Json {
    let mut p = declaration(
        vec![
            s("h", call("embed"), "x @E @W1"),
            s("zero", lit("f64", "0.0"), ""),
            s("r", op("mul"), "h zero"),
            s("y", call("head"), "h r @Wout"),
        ],
        definitions(),
        json!({
            "E": {"dtype": "f64", "shape": [V, D]}, "W1": {"dtype": "f64", "shape": [D, D]},
            "Wout": {"dtype": "f64", "shape": [D, V]},
        }),
    );
    p["program"]["definitions"]
        .as_object_mut()
        .unwrap()
        .remove("pick");
    p
}

struct Replay {
    native: Json,
    calls: Cell<usize>,
}

impl Replay {
    fn new() -> Self {
        let text = include_str!("fixtures/mix0_native.json");
        Self {
            native: serde_json::from_str(text).unwrap(),
            calls: Cell::new(0),
        }
    }
    fn native(&self, a: i64, b: i64) -> (i64, u64) {
        let row = self.native["rows"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["a"] == a && r["b"] == b)
            .unwrap();
        (
            row["native"].as_i64().unwrap(),
            row["steps"].as_u64().unwrap(),
        )
    }
}

impl Capabilities for Replay {
    fn signature(&self, program: &str, contract: &str) -> Result<Signature, ProgramError> {
        if program == PROGRAM && contract == CONTRACT {
            Ok(Signature {
                inputs: 2,
                results: 1,
            })
        } else {
            Err(ProgramError::Refused(format!(
                "no {program} under {contract}"
            )))
        }
    }
    fn invoke(&self, program: &str, contract: &str, args: &[i64], limits: CallLimits) -> Receipt {
        self.calls.set(self.calls.get() + 1);
        let inside = |v: i64| (0..=200).contains(&v);
        // synthetic: the draft contract's box, the first argument outside reported
        let (outcome, steps, origin) = match args.iter().position(|&v| !inside(v)) {
            Some(argument) => (
                CallOutcome::OutsideDomain { argument },
                0,
                "synthetic box [0, 200]^2",
            ),
            None => {
                let (value, steps) = self.native(args[0], args[1]);
                assert!(steps <= limits.steps);
                (
                    CallOutcome::Success(vec![value]),
                    steps,
                    "native qlm 9b21fdd",
                )
            }
        };
        Receipt {
            program: program.into(),
            contract: contract.into(),
            outcome,
            logical_steps: steps,
            physical_steps: steps,
            native: vec![("origin".into(), origin.into())],
        }
    }
}

const CALLS: CallBudget = CallBudget {
    steps_per_step: 10,
    steps_per_session: 1000,
};

/// Per token: operand a, operand b, the result list, the outcome code.
type Seen = Vec<(i64, i64, Vec<i64>, i64)>;

fn run_mixed(table: f64) -> (Vec<Vec<f64>>, Seen, String) {
    let a = admitted(&mixed(CONTRACT));
    let (k, h) = (Kernels::none(), Replay::new());
    let mut m = Machine::new(&a, weights(table), &k, BUDGET)
        .unwrap()
        .with_capabilities(&h, CALLS)
        .unwrap();
    let (mut logits, mut seen, mut records) = (vec![], vec![], String::new());
    for t in 0..V {
        let out = m.feed(Some(t)).unwrap();
        logits.push(out[0].as_f64().unwrap().to_vec());
        let d = out[3].as_i64().unwrap().to_vec();
        seen.push((
            out[1].integer().unwrap(),
            out[2].integer().unwrap(),
            d,
            out[4].integer().unwrap(),
        ));
        assert_eq!(m.invocations().len(), 1, "one receipt per step");
        records += &format!("{:?}\n", m.invocations());
    }
    (logits, seen, records)
}

fn run_neural(table: f64, rows: &[Option<Vec<f64>>]) -> Vec<Vec<f64>> {
    let a = admitted(&neural_only());
    let k = Kernels::none();
    let mut w = weights(table);
    w.remove("Wa");
    w.remove("Wb");
    w.remove("R");
    let mut m = Machine::new(&a, w, &k, BUDGET).unwrap();
    m.overrides = rows
        .iter()
        .enumerate()
        .filter_map(|(t, r)| {
            r.as_ref().map(|r| Override {
                step: t,
                path: "r".into(),
                value: std::sync::Arc::new(Tensor::f64s(&[D], r.clone()).unwrap()),
            })
        })
        .collect();
    (0..V)
        .map(|t| m.feed(Some(t)).unwrap()[0].as_f64().unwrap().to_vec())
        .collect()
}

#[test]
fn neural_operands_reach_the_capability_and_its_result_reaches_the_logits() {
    let (logits, seen, _) = run_mixed(1.0);
    let replay = Replay::new();
    let w = weights(1.0);
    let r = w["R"].as_f64().unwrap().to_vec();
    let mut rows = vec![];
    for t in 0..V {
        let (a, b, d, o) = &seen[t];
        // the network chose the operands it was built to choose
        assert_eq!(
            (*a, *b),
            (20 * FA[t] as i64 - 40, 20 * FB[t] as i64 - 40),
            "token {t}"
        );
        let inside = (0..=200).contains(a) && (0..=200).contains(b);
        if inside {
            // success: the native value, and its row of R in the logits
            assert_eq!(
                (*o, d.as_slice()),
                (0, &[replay.native(*a, *b).0][..]),
                "token {t}"
            );
            let k = d[0] as usize;
            rows.push(Some(r[k * D..(k + 1) * D].to_vec()));
        } else {
            // refusal: code 1, no value, and nothing added
            assert_eq!((*o, d.len()), (1, 0), "token {t}");
            rows.push(None);
        }
    }
    assert_eq!(rows.iter().filter(|r| r.is_some()).count(), 8);
    // bit for bit: the mixed program equals the neural one with R[d] put in by hand, or nothing on a refusal
    let expected = run_neural(1.0, &rows);
    for t in 0..V {
        let same = logits[t]
            .iter()
            .zip(&expected[t])
            .all(|(x, y)| x.to_bits() == y.to_bits());
        assert!(same, "token {t}");
    }
}

#[test]
fn with_a_zero_table_the_mixed_program_is_the_neural_one() {
    let (logits, _, _) = run_mixed(0.0);
    let expected = run_neural(0.0, &vec![None; V]);
    for t in 0..V {
        assert!(
            logits[t]
                .iter()
                .zip(&expected[t])
                .all(|(x, y)| x.to_bits() == y.to_bits()),
            "token {t}"
        );
    }
}

#[test]
fn two_runs_give_the_same_receipts_and_values() {
    let (l1, s1, r1) = run_mixed(1.0);
    let (l2, s2, r2) = run_mixed(1.0);
    assert_eq!(s1, s2);
    assert_eq!(r1, r2);
    assert!(l1
        .iter()
        .flatten()
        .zip(l2.iter().flatten())
        .all(|(x, y)| x.to_bits() == y.to_bits()));
}

#[test]
fn the_contract_is_in_the_program_id_and_the_neural_definitions_keep_theirs() {
    let (one, other) = (
        admitted(&mixed(CONTRACT)),
        admitted(&mixed(&"1".repeat(64))),
    );
    assert_ne!(one.program_id(), other.program_id());
    for def in ["embed", "pick", "head"] {
        assert_eq!(
            one.definition_ids()[def],
            other.definition_ids()[def],
            "{def}"
        );
    }
    // and a host that does not hold the other contract refuses to bind it
    let (k, h) = (Kernels::none(), Replay::new());
    let e = Machine::new(&other, weights(1.0), &k, BUDGET)
        .unwrap()
        .with_capabilities(&h, CALLS)
        .err()
        .unwrap();
    assert!(e.to_string().contains("no 8335ee"), "{e}");
}
