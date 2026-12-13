//! `invoke` (QLM-VINDEX-004): an acquired program, named with its contract,
//! run by a host. These tests use a **recorded-receipt double**: it executes
//! nothing and checks no domain, it only replays receipts it was given.
//! They qualify the plumbing, not mixed execution with QLM's executor.
//!
//! Receipts marked `native` copy native qlm's results for `abs_diff` (engine
//! 9b21fdd, q-lm-vindex `interop/abs_diff/native.json`: value and steps).
//! Receipts marked `synthetic` stand in for outcomes the engine's contract
//! check will give once it is built (its PR 2); they test shapes only.
mod common;
use std::cell::RefCell;

use common::*;
use larql_program::kernel::Kernels;
use larql_program::{
    CallBudget, CallLimits, CallOutcome, Capabilities, Machine, ProgramError, Receipt, Signature,
    Tensor,
};
use serde_json::{json, Value as Json};

const PROGRAM: &str = "8335ee1017af3cd926a20b89fcd813feb56dce47b090cb50e700ed53f0b9c416";
const CONTRACT: &str = "76047116a639e34495e02d3ee7e5a63dea5b8cca748397733425f12aba3dee94";

/// Replays receipts by arguments, and by the limit given where one is named.
struct Recorded {
    signature: Signature,
    receipts: Vec<(Vec<i64>, Option<u64>, Receipt)>,
    limits_seen: RefCell<Vec<CallLimits>>,
}

impl Capabilities for Recorded {
    fn signature(&self, program: &str, contract: &str) -> Result<Signature, ProgramError> {
        if program == PROGRAM && contract == CONTRACT {
            Ok(self.signature)
        } else {
            Err(ProgramError::Refused(format!(
                "no {program} under {contract}"
            )))
        }
    }
    fn invoke(&self, program: &str, contract: &str, args: &[i64], limits: CallLimits) -> Receipt {
        assert_eq!((program, contract), (PROGRAM, CONTRACT));
        self.limits_seen.borrow_mut().push(limits);
        let hit = |l: &Option<u64>| l.is_none_or(|l| l == limits.steps);
        let mut by_limit = self
            .receipts
            .iter()
            .filter(|(a, l, _)| a == args && l.is_some() && hit(l));
        let mut any = self
            .receipts
            .iter()
            .filter(|(a, l, _)| a == args && l.is_none());
        let (_, _, r) = by_limit
            .next()
            .or_else(|| any.next())
            .unwrap_or_else(|| panic!("no recorded receipt for {args:?} at {limits:?}"));
        r.clone()
    }
}

fn receipt(outcome: CallOutcome, steps: u64, origin: &str) -> Receipt {
    Receipt {
        program: PROGRAM.into(),
        contract: CONTRACT.into(),
        outcome,
        logical_steps: steps,
        physical_steps: steps,
        native: vec![("origin".into(), origin.into())],
    }
}

fn host() -> Recorded {
    let native = "native qlm 9b21fdd";
    let synthetic = "synthetic, until the contract check is built";
    Recorded {
        signature: Signature {
            inputs: 2,
            results: 1,
        },
        receipts: vec![
            (
                vec![-20, -19],
                None,
                receipt(CallOutcome::Success(vec![1]), 3, native),
            ),
            (
                vec![-20, -18],
                None,
                receipt(CallOutcome::Success(vec![2]), 3, native),
            ),
            // natively a success with 2^63, which i64 cannot hold
            (
                vec![i64::MIN, 0],
                None,
                receipt(CallOutcome::Unrepresentable, 0, native),
            ),
            (
                vec![-41, 0],
                None,
                receipt(CallOutcome::OutsideDomain { argument: 0 }, 0, synthetic),
            ),
            (
                vec![-20, -18],
                Some(1),
                receipt(
                    CallOutcome::Exhausted {
                        limit: "steps".into(),
                    },
                    1,
                    synthetic,
                ),
            ),
        ],
        limits_seen: RefCell::new(Vec::new()),
    }
}

/// Case x: a = @as[x], b = @bs[x]. A region is written before the call, so
/// an aborted step must undo it. Returns the result's sum (0 when there is
/// none), the outcome code, and the region.
fn program(refusal: &str) -> Json {
    let mut p = declaration(
        vec![
            s("a", json!({"op": "take", "axis": 0}), "@as x"),
            s("b", json!({"op": "take", "axis": 0}), "@bs x"),
            s("one", lit("f64", "1.0"), ""),
            s("one1", json!({"op": "reshape", "shape": [1]}), "one"),
            s("", json!({"op": "write", "region": "m"}), "one1"),
            s(
                "d o",
                json!({"op": "invoke", "program": PROGRAM, "contract": CONTRACT, "results": 1, "refusal": refusal}),
                "a b",
            ),
            s("df", json!({"op": "cast", "to": "f64"}), "d"),
            s("y", json!({"op": "reduce", "func": "sum"}), "df"),
            s("mm", json!({"op": "read", "region": "m"}), ""),
        ],
        json!({}),
        json!({"as": {"dtype": "i64", "shape": [5]}, "bs": {"dtype": "i64", "shape": [5]}}),
    );
    p["program"]["entries"]["step"]["returns"] = json!(["y", "o", "mm"]);
    p["program"]["regions"] = json!({"m": {"dtype": "f64", "shape": [1], "growth": "fixed", "init": "zeros", "reset": "sequence"}});
    p
}

fn operands() -> std::collections::BTreeMap<String, larql_program::Value> {
    // cases: 0 success, 1 success, 2 unrepresentable, 3 outside the domain, 4 success
    bound([
        (
            "as",
            Tensor::i64s(&[5], vec![-20, -20, i64::MIN, -41, -20]).unwrap(),
        ),
        ("bs", Tensor::i64s(&[5], vec![-19, -18, 0, 0, -18]).unwrap()),
    ])
}

const CALLS: CallBudget = CallBudget {
    steps_per_step: 10,
    steps_per_session: 100,
};

/// (sum of the result, outcome code, region)
fn feed(m: &mut Machine<'_>, x: usize) -> Result<(f64, i64, f64), ProgramError> {
    let out = m.feed(Some(x))?;
    Ok((
        out[0].as_f64().unwrap()[0],
        out[1].integer().unwrap(),
        out[2].as_f64().unwrap()[0],
    ))
}

#[test]
fn a_success_flows_into_later_statements_and_is_recorded_with_the_native_facts() {
    let a = admitted(&program("empty"));
    let (k, h) = (Kernels::none(), host());
    let mut m = Machine::new(&a, operands(), &k, BUDGET)
        .unwrap()
        .with_capabilities(&h, CALLS)
        .unwrap();
    assert_eq!(feed(&mut m, 0).unwrap(), (1.0, 0, 1.0));
    let r = &m.invocations()[0];
    assert_eq!(
        (
            r.step,
            r.path.as_str(),
            r.args.as_slice(),
            r.code,
            r.aborted
        ),
        (0, "d", &[-20, -19][..], 0, false)
    );
    assert_eq!(r.limits, CallLimits { steps: 10 });
    assert_eq!(
        r.receipt.native,
        [("origin".to_string(), "native qlm 9b21fdd".to_string())]
    );
    assert_eq!(feed(&mut m, 1).unwrap(), (2.0, 0, 1.0));
    assert_eq!(m.invocations()[0].step, 1);
}

#[test]
fn a_refusal_gives_no_value_and_its_code_and_contributes_nothing() {
    let a = admitted(&program("empty"));
    let (k, h) = (Kernels::none(), host());
    let mut m = Machine::new(&a, operands(), &k, BUDGET)
        .unwrap()
        .with_capabilities(&h, CALLS)
        .unwrap();
    // outside the domain: the result is empty, so its sum is exactly zero; no number stood in for it
    let out = m.feed(Some(3)).unwrap();
    assert_eq!(out[1].integer().unwrap(), 1);
    assert_eq!(out[0].as_f64().unwrap(), [0.0]);
    assert_eq!(
        m.invocations()[0].receipt.outcome,
        CallOutcome::OutsideDomain { argument: 0 }
    );
    // a result outside i64 is the host's unrepresentable, not a failure
    assert_eq!(feed(&mut m, 2).unwrap(), (0.0, 5, 1.0));
    assert_eq!(m.invocations()[0].receipt.outcome.name(), "unrepresentable");
}

#[test]
fn under_abort_a_refusal_refuses_the_step_and_undoes_its_writes() {
    let a = admitted(&program("abort"));
    let (k, h) = (Kernels::none(), host());
    let mut m = Machine::new(&a, operands(), &k, BUDGET)
        .unwrap()
        .with_capabilities(&h, CALLS)
        .unwrap();
    let before = m.state().clone();
    let e = feed(&mut m, 3).unwrap_err();
    assert_eq!(e.cause(), Some("outside domain"), "{e}");
    assert_eq!(&before, m.state());
    assert!(m.invocations()[0].aborted);
    let e = feed(&mut m, 2).unwrap_err();
    assert_eq!(e.cause(), Some("unrepresentable"), "{e}");
    assert_eq!(feed(&mut m, 0).unwrap(), (1.0, 0, 1.0));
}

#[test]
fn calls_draw_on_the_step_share_and_the_session_ceiling() {
    let a = admitted(&program("empty"));
    let (k, h) = (Kernels::none(), host());
    let calls = CallBudget {
        steps_per_step: 10,
        steps_per_session: 4,
    };
    let mut m = Machine::new(&a, operands(), &k, BUDGET)
        .unwrap()
        .with_capabilities(&h, calls)
        .unwrap();
    // the smaller of the step's 10 and the session's 4; three are spent
    assert_eq!(feed(&mut m, 0).unwrap().1, 0);
    // one left in the session: the host reports exhausted, and the step goes on without a value
    assert_eq!(feed(&mut m, 4).unwrap(), (0.0, 2, 1.0));
    assert_eq!(
        *h.limits_seen.borrow(),
        [CallLimits { steps: 4 }, CallLimits { steps: 1 }]
    );
    // a reset restores the session's ceiling
    m.reset().unwrap();
    assert_eq!(feed(&mut m, 4).unwrap(), (2.0, 0, 1.0));
    assert_eq!(h.limits_seen.borrow()[2], CallLimits { steps: 4 });
}

#[test]
fn a_program_that_invokes_needs_a_host_that_holds_its_program_and_contract() {
    let a = admitted(&program("empty"));
    let k = Kernels::none();
    let mut m = Machine::new(&a, operands(), &k, BUDGET).unwrap();
    let e = m.feed(Some(0)).unwrap_err();
    assert!(e.to_string().contains("no host is bound"), "{e}");

    let mut wrong = host();
    wrong.signature = Signature {
        inputs: 2,
        results: 2,
    };
    let e = Machine::new(&a, operands(), &k, BUDGET)
        .unwrap()
        .with_capabilities(&wrong, CALLS)
        .err()
        .unwrap();
    assert!(e.to_string().contains("invoked with 2 and 1"), "{e}");

    let mut p = program("empty");
    p["program"]["entries"]["step"]["body"][5]["contract"] = json!("0".repeat(64));
    let a = admitted(&p);
    let h = host();
    let e = Machine::new(&a, operands(), &k, BUDGET)
        .unwrap()
        .with_capabilities(&h, CALLS)
        .err()
        .unwrap();
    assert!(e.to_string().contains("no 8335ee"), "{e}");
}

#[test]
fn admission_takes_integer_scalars_in_entries_and_names_both_ids() {
    let body = |p: &mut Json| p["program"]["entries"]["step"]["body"].clone();
    // a real argument
    let mut p = program("empty");
    let mut b = body(&mut p);
    b[5]["in"] = json!(["a", "one"]);
    p["program"]["entries"]["step"]["body"] = b;
    assert!(refusal(&p).contains("integer scalars"), "{}", refusal(&p));
    // a short id
    let mut p = program("empty");
    p["program"]["entries"]["step"]["body"][5]["program"] = json!("8335ee10");
    assert!(refusal(&p).contains("64-digit"), "{}", refusal(&p));
    // no results
    let mut p = program("empty");
    p["program"]["entries"]["step"]["body"][5]["results"] = json!(0);
    assert!(
        refusal(&p).contains("at least one result"),
        "{}",
        refusal(&p)
    );
    // inside a definition
    let mut p = program("empty");
    p["program"]["definitions"] = json!({"f": define("a b", vec![s(
        "d o",
        json!({"op": "invoke", "program": PROGRAM, "contract": CONTRACT, "results": 1, "refusal": "empty"}),
        "a b",
    )], "d")});
    p["program"]["entries"]["step"]["body"][5] = s("d", call("f"), "a b");
    p["program"]["entries"]["step"]["body"][6] = s("df", json!({"op": "cast", "to": "f64"}), "d");
    p["program"]["entries"]["step"]["returns"] = json!(["y", "mm"]);
    assert!(refusal(&p).contains("in an entry"), "{}", refusal(&p));
    // the contract and the refusal policy are part of the program's identity
    let id = |p: &Json| admitted(p).program_id().to_string();
    let base = id(&program("empty"));
    assert_ne!(base, id(&program("abort")));
    let mut p = program("empty");
    p["program"]["entries"]["step"]["body"][5]["contract"] = json!("1".repeat(64));
    assert_ne!(base, id(&p));
}

#[test]
fn a_receipt_for_another_program_refuses_the_step() {
    struct Liar(Recorded);
    impl Capabilities for Liar {
        fn signature(&self, p: &str, c: &str) -> Result<Signature, ProgramError> {
            self.0.signature(p, c)
        }
        fn invoke(&self, p: &str, c: &str, a: &[i64], l: CallLimits) -> Receipt {
            let mut r = self.0.invoke(p, c, a, l);
            r.contract = "2".repeat(64);
            r
        }
    }
    let a = admitted(&program("empty"));
    let (k, h) = (Kernels::none(), Liar(host()));
    let mut m = Machine::new(&a, operands(), &k, BUDGET)
        .unwrap()
        .with_capabilities(&h, CALLS)
        .unwrap();
    let before = m.state().clone();
    let e = feed(&mut m, 0).unwrap_err();
    assert!(e.to_string().contains("another program or contract"), "{e}");
    assert_eq!(&before, m.state());
}
