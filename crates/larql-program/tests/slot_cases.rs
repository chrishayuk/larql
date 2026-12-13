//! The shared slot-commit cases (QLM-VINDEX, with the Rust engine), on the
//! declared side. `fixtures/slot_commit_refusals.jsonl` is byte for byte the
//! engine's file (sha256 e20aa34d…b225; qlm PR #116, d423dcf, where the engine
//! agrees on every byte).
//!
//! The store is two fixed regions over key × slot (value, time) and a clock,
//! written with `write_at`. A commit is fed as tokens: the subject, then the
//! span, then END.
//!
//! **What this qualifies, and what it does not.** It checks the dumps before
//! and after every commit, so the values, times and clock. It also checks
//! that a refused commit changes nothing and that the next commit takes the
//! next clock value. The engine refuses on its node and edge budgets, which
//! have no declared counterpart. Here each refusal is forced with the step
//! work budget: once before any write, and once at the last charge of the
//! step, after earlier writes ran. That shows the transaction is atomic. It
//! does not show the same resource budgets.
mod common;
use common::*;
use larql_program::kernel::Kernels;
use larql_program::{Budget, Machine, Tensor};
use serde_json::{json, Value as Json};

const V: usize = 12;
const C: usize = 3;
const END: usize = V;

fn program() -> Json {
    let wa = |region: &str, rows: &str, vals: &str| {
        s(
            "",
            json!({"op": "write_at", "region": region, "conflict": "last"}),
            &format!("{rows} {vals}"),
        )
    };
    let mut p = declaration(
        vec![
            s("", json!({"op": "append", "region": "span"}), "x"),
            s("y", json!({"op": "read", "region": "clock"}), ""),
            s("vv", json!({"op": "read", "region": "val"}), ""),
            s("tt", json!({"op": "read", "region": "tim"}), ""),
        ],
        json!({}),
        json!({
            "slot_of": {"dtype": "i64", "shape": [V]},
            "value": {"dtype": "i64", "shape": [V]},
            "addressable": {"dtype": "i64", "shape": [V]},
        }),
    );
    p["program"]["entries"]["step"]["input"]["below"] = json!(END + 1);
    // both entries return the same types: the clock and the two regions
    p["program"]["entries"]["step"]["returns"] = json!(["y", "vv", "tt"]);
    p["program"]["entries"]["commit"] = json!({
        "input": {"name": "x", "below": END + 1, "only": END},
        "body": [
            s("S", json!({"op": "read", "region": "span"}), ""),
            s("n", op("length"), "S"),
            s("zero", lit("i64", "0"), ""),
            s("subj", json!({"op": "take", "axis": 0}), "S zero"),
            s("at", op("range"), "n"),
            // 1 after the first position (the subject), from the position itself
            s("rest", json!({"op": "bucket", "edges": [0]}), "at"),
            s("d", op("sub"), "S subj"),
            s("b", json!({"op": "bucket", "edges": [-1, 0]}), "d"),
            s("two", lit("i64", "2"), ""),
            s("t", op("sub"), "two b"),
            s("eq", op("mul"), "b t"),
            s("one", lit("i64", "1"), ""),
            s("ne", op("sub"), "one eq"),
            s("vS", json!({"op": "take", "axis": 0}), "@value S"),
            s("f0", op("mul"), "vS ne"),
            s("fm", op("mul"), "f0 rest"),
            s("fmf", json!({"op": "cast", "to": "f64"}), "fm"),
            s("rows", json!({"op": "select", "keep": "positive", "ties": "lowest_index"}), "fmf"),
            s("fw", json!({"op": "take", "axis": 0}), "S rows"),
            s("fcl", json!({"op": "take", "axis": 0}), "@slot_of fw"),
            s("cc", lit("i64", &C.to_string()), ""),
            s("base", op("mul"), "subj cc"),
            s("cells", op("add"), "base fcl"),
            s("clk", json!({"op": "read", "region": "clock"}), ""),
            s("clk2", op("add"), "clk one"),
            s("", json!({"op": "write", "region": "clock"}), "clk2"),
            s("fz", op("mul"), "fw zero"),
            s("ft", op("add"), "fz clk2"),
            wa("val", "cells", "fw"),
            wa("tim", "cells", "ft"),
            // reverse links: each addressable value gets the subject in slot_of[subject]
            s("aw", json!({"op": "take", "axis": 0}), "@addressable S"),
            s("lm", op("mul"), "fm aw"),
            s("lmf", json!({"op": "cast", "to": "f64"}), "lm"),
            s("rows2", json!({"op": "select", "keep": "positive", "ties": "lowest_index"}), "lmf"),
            s("o", json!({"op": "take", "axis": 0}), "S rows2"),
            s("csub", json!({"op": "take", "axis": 0}), "@slot_of subj"),
            s("ob", op("mul"), "o cc"),
            s("cells2", op("add"), "ob csub"),
            s("oz", op("mul"), "o zero"),
            s("ov", op("add"), "oz subj"),
            s("ot", op("add"), "oz clk2"),
            wa("val", "cells2", "ov"),
            wa("tim", "cells2", "ot"),
            s("", json!({"op": "clear", "region": "span"}), ""),
            s("y", json!({"op": "read", "region": "clock"}), ""),
            s("vv", json!({"op": "read", "region": "val"}), ""),
            s("tt", json!({"op": "read", "region": "tim"}), ""),
        ],
        "returns": ["y", "vv", "tt"],
    });
    let fixed = |shape: Json| json!({"dtype": "i64", "shape": shape, "growth": "fixed", "init": "zeros", "reset": "sequence"});
    p["program"]["regions"] = json!({
        "val": fixed(json!([V * C])),
        "tim": fixed(json!([V * C])),
        "clock": fixed(json!([1])),
        "span": {"dtype": "i64", "shape": [], "growth": "append", "init": "empty", "reset": "sequence"},
    });
    p
}

fn operands(config: &Json) -> std::collections::BTreeMap<String, larql_program::Value> {
    let ints = |k: &str| {
        config[k]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap())
            .collect::<Vec<_>>()
    };
    bound([
        ("slot_of", Tensor::i64s(&[V], ints("slot_of")).unwrap()),
        ("value", Tensor::i64s(&[V], ints("value")).unwrap()),
        (
            "addressable",
            Tensor::i64s(&[V], ints("addressable")).unwrap(),
        ),
    ])
}

/// The agreed dump: `{"clock":C,"entries":[[key,[[slot,value,time],...]],...]}`,
/// keys and slots ascending, only keys holding a slot (time above 0).
fn dump(m: &Machine<'_>) -> String {
    let st = m.state();
    let (val, tim) = (st["val"].as_i64().unwrap(), st["tim"].as_i64().unwrap());
    let mut entries = vec![];
    for key in 0..V {
        let held: Vec<Json> = (0..C)
            .filter(|c| tim[key * C + c] > 0)
            .map(|c| json!([c, val[key * C + c], tim[key * C + c]]))
            .collect();
        if !held.is_empty() {
            entries.push(json!([key, held]));
        }
    }
    serde_json::to_string(&json!({"clock": st["clock"].as_i64().unwrap()[0], "entries": entries}))
        .unwrap()
}

/// A dump from the file, written again compactly with its keys in the agreed order.
fn expected(d: &Json) -> String {
    serde_json::to_string(&json!({"clock": d["clock"], "entries": d["entries"]})).unwrap()
}

fn push(m: &mut Machine<'_>, commit: &Json) {
    m.feed(Some(commit["subject"].as_u64().unwrap() as usize))
        .unwrap();
    for t in commit["span"].as_array().unwrap() {
        m.feed(Some(t.as_u64().unwrap() as usize)).unwrap();
    }
}

const LARGE: Budget = Budget {
    work_per_step: 1 << 20,
};

#[test]
fn the_shared_slot_cases_hold_on_the_declared_side() {
    let text = include_str!("fixtures/slot_commit_refusals.jsonl");
    let a = admitted(&program());
    let k = Kernels::none();
    let mut checked = 0;
    for line in text.lines() {
        let case: Json = serde_json::from_str(line).unwrap();
        let name = case["case"].as_str().unwrap();
        let ops = operands(&case["config"]);
        let mut m = Machine::new(&a, ops.clone(), &k, LARGE).unwrap();
        let commits = case["commits"].as_array().unwrap();
        let refused = !case["refused"].is_null();
        // a control's last commit is the one that fits
        let before_upto = if refused {
            commits.len()
        } else {
            commits.len() - 1
        };
        for c in &commits[..before_upto] {
            push(&mut m, c);
            m.feed(Some(END)).unwrap();
        }
        assert_eq!(dump(&m), expected(&case["before"]), "{name}: before");
        if refused {
            // the refused span is staged, then the commit is refused, by the budget
            push(&mut m, &case["refused"]);
            let staged = m.state().clone();
            let steps = m.steps();
            // the work the commit needs: the smallest budget with which it goes through
            let fits = |budget: usize| {
                let mut t = Machine::new(
                    &a,
                    ops.clone(),
                    &k,
                    Budget {
                        work_per_step: budget,
                    },
                )
                .unwrap();
                t.restore(staged.clone(), steps).unwrap();
                t.feed(Some(END)).is_ok()
            };
            let (mut lo, mut hi) = (1usize, 1 << 20);
            while lo < hi {
                let mid = (lo + hi) / 2;
                if fits(mid) {
                    hi = mid
                } else {
                    lo = mid + 1
                }
            }
            for budget in [1, lo - 1] {
                let mut t = Machine::new(
                    &a,
                    ops.clone(),
                    &k,
                    Budget {
                        work_per_step: budget,
                    },
                )
                .unwrap();
                t.restore(staged.clone(), steps).unwrap();
                let e = t.feed(Some(END)).unwrap_err();
                assert_eq!(e.cause(), Some("exhausted"), "{name} at {budget}: {e}");
                assert_eq!(
                    t.state(),
                    &staged,
                    "{name} at {budget}: the state is as it was"
                );
                assert_eq!(
                    dump(&t),
                    expected(&case["after"]),
                    "{name} at {budget}: after"
                );
                if budget == lo - 1 {
                    // refused at the last charge: the writes before it ran, and were undone
                    let w = t.writes();
                    let earlier = &w[..w.len() - 1];
                    assert!(
                        !earlier.is_empty()
                            && earlier.iter().all(|r| r.refused.is_none())
                            && earlier.iter().any(|r| r.changed > 0),
                        "{name}: {w:?}"
                    );
                    assert_eq!(w.last().unwrap().refused, Some("exhausted"), "{name}");
                }
            }
            // the store did not change, so the next commit starts from the state before the refused span
            m = Machine::new(&a, ops.clone(), &k, LARGE).unwrap();
            for c in commits {
                push(&mut m, c);
                m.feed(Some(END)).unwrap();
            }
        } else {
            push(&mut m, &commits[commits.len() - 1]);
            m.feed(Some(END)).unwrap();
            assert_eq!(dump(&m), expected(&case["after"]), "{name}: after");
        }
        push(&mut m, &case["next"]);
        m.feed(Some(END)).unwrap();
        assert_eq!(
            dump(&m),
            expected(&case["after_next"]),
            "{name}: after the next commit"
        );
        checked += 1;
    }
    assert_eq!(checked, 5);
}
