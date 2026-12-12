//! S1, S2: what the session keeps, what it refuses, and that nothing is lost
//! on the way to a choice.

use std::collections::BTreeMap;
use std::sync::Arc;

use larql_vindex::format::program::runtime::{
    ir::Class, kernel::Kernels, Budget, Limits, Tensor, Value,
};
use larql_vindex::format::program::{write_program_container, ProgramSource};
use serde_json::{json, Value as Json};

use super::*;
use crate::layer_graph::generate::eos::EosConfig;
use crate::layer_graph::generate::sampling::SamplingConfig;
use crate::vindex3::{generate_session, LogitsSession};

const LIMITS: Limits = Limits {
    elements: 1 << 10,
    statements: 100,
    depth: 4,
};
const BUDGET: Budget = Budget {
    work_per_step: 1 << 12,
};
/// Less than f32 can see next to 1.
const HAIR: f64 = 1e-12;

/// Scores are row `x` of a table, plus nothing; the program also counts.
fn model(dtype: &str, begin: bool) -> (tempfile::TempDir, ProgramModel) {
    let rows = [1.0, 1.0 + HAIR, 0.0, 0.5, 0.1, 3.0, 2.0, 0.0, 1.0];
    let table = match dtype {
        "f64" => Tensor::f64s(&[3, 3], rows.to_vec()),
        _ => Tensor::f32s(&[3, 3], rows.iter().map(|&x| x as f32).collect()),
    };
    let score = |x: &str| {
        json!([
            {"let": ["y"], "op": "take", "axis": 0, "in": ["@table", x]},
            {"let": ["n"], "op": "length", "in": ["y"]}
        ])
    };
    let mut step = score("x").as_array().unwrap().clone();
    step.push(json!({"let": ["seen"], "op": "read", "region": "seen"}));
    step.push(json!({"op": "append", "region": "seen", "in": ["x"]}));
    let mut entries = json!({"step": {
        "input": {"name": "x", "below": 3}, "body": step, "returns": ["y", "n"]
    }});
    if begin {
        let mut body = vec![json!({"let": ["start"], "op": "const", "dtype": "i64", "value": "0"})];
        body.extend(score("start").as_array().unwrap().clone());
        entries["begin"] = json!({"input": null, "body": body, "returns": ["y", "n"]});
    }
    let declaration = json!({
        "program": {
            "regions": {"seen": {"dtype": "i64", "shape": [], "growth": "append",
                                 "init": "empty", "reset": "sequence", "limit": 4}},
            "entries": entries,
            "observe": {"row": "y"}
        },
        "numerics": {"order": "ascending", "authority": "this test", "tolerance": "0"},
        "operands": {"table": {"dtype": dtype, "shape": [3, 3]}}
    });
    let operands: BTreeMap<String, Value> =
        BTreeMap::from([("table".to_string(), Arc::new(table.unwrap()))]);
    let dir = tempfile::tempdir().unwrap();
    let source = ProgramSource {
        model: "miniature",
        source: Json::Null,
        declaration: serde_json::from_value(declaration).unwrap(),
        operands: &operands,
        vocabulary: None,
    };
    write_program_container(dir.path(), source, LIMITS).unwrap();
    let model = ProgramModel::open(dir.path(), LIMITS, "y", Kernels::none()).unwrap();
    (dir, model)
}

fn f64s(scores: &Scores) -> &[f64] {
    match scores {
        Scores::F64(v) => v,
        Scores::F32(_) => panic!("narrowed"),
    }
}

#[test]
fn f64_scores_leave_with_every_bit_and_decide_the_token() {
    let (_dir, model) = model("f64", false);
    let mut session = model.session(BUDGET).unwrap();
    let scores = session.prefill(&[2, 0]).unwrap();
    let expected = [1.0, 1.0 + HAIR, 0.0];
    for (a, b) in f64s(&scores).iter().zip(expected) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    assert_eq!(session.observed()["row"].as_f64().unwrap(), expected);
    assert_eq!(Choose::new(Rule::Greedy).unwrap().pick(&scores).unwrap(), 1);
    assert_eq!(session.position(), 2);
}

/// The control: round first, and the model's choice is gone.
#[test]
fn rounding_first_changes_the_token() {
    let (_dir, model) = model("f64", false);
    let mut narrow = F32Session::narrowing(&model, BUDGET).unwrap();
    let scores = Scores::F32(narrow.prefill(&[0]).unwrap());
    assert_eq!(Choose::new(Rule::Greedy).unwrap().pick(&scores).unwrap(), 0);
    assert_eq!(narrow.inner().position(), narrow.position());
}

#[test]
fn the_f32_interface_refuses_an_f64_model_unless_told_to_round() {
    let (_dir, model) = model("f64", false);
    let e = F32Session::lossless(&model, BUDGET).err().unwrap();
    assert!(e.to_string().contains("this interface carries F32"), "{e}");
}

#[test]
fn an_f32_program_runs_behind_the_existing_generator_unchanged() {
    let (_dir, model) = model("f32", false);
    let mut session = F32Session::lossless(&model, BUDGET).unwrap();
    let eos = EosConfig::default();
    let made = generate_session(
        &mut session,
        &[1],
        3,
        SamplingConfig::greedy(),
        &eos,
        |_| {},
    )
    .unwrap();
    // 1 -> 2 -> 0, and 0's two equal scores go to the higher id there
    assert_eq!(made.tokens, [2, 0, 1]);
    // the same scores through the new path: the tie goes to the lower id
    let mut session = model.session(BUDGET).unwrap();
    let mut greedy = Choose::new(Rule::Greedy).unwrap();
    let made = generate(&mut session, &[1], 3, None, &mut greedy).unwrap();
    assert_eq!(made.tokens, [2, 0, 0]);
}

#[test]
fn a_program_may_predict_before_any_token() {
    let (_dir, with) = model("f64", true);
    let mut session = with.session(BUDGET).unwrap();
    assert_eq!(f64s(session.before_any_token().unwrap())[1], 1.0 + HAIR);
    assert_eq!(session.position(), 0);
    let mut greedy = Choose::new(Rule::Greedy).unwrap();
    let made = generate(&mut session, &[], 9, Some(2), &mut greedy).unwrap();
    assert_eq!((made.tokens, made.ended), (vec![1], true));
    assert!(generate(&mut session, &[], 1, None, &mut greedy).is_err());

    let (_dir, without) = model("f64", false);
    let mut session = without.session(BUDGET).unwrap();
    assert!(session.before_any_token().is_none());
    assert!(generate(&mut session, &[], 1, None, &mut greedy).is_err());
    assert!(session.prefill(&[]).is_err());
}

/// X5: a limit reached part way through a prompt leaves no trace.
#[test]
fn a_prefill_that_fails_consumes_nothing() {
    let (_dir, model) = model("f64", true);
    let mut session = model.session(BUDGET).unwrap();
    session.prefill(&[0, 1]).unwrap();
    let before = session.save();
    for bad in [&[0, 1, 2][..], &[0, 7]] {
        assert!(session.prefill(bad).is_err());
        assert_eq!(session.save(), before);
        assert_eq!(session.position(), 2);
    }
    assert!(session.prefill(&[0, 1]).is_ok());
}

#[test]
fn a_saved_sequence_resumes_only_in_the_same_model() {
    let (_dir, a) = model("f64", true);
    let (_dir, b) = model("f32", true);
    let mut first = a.session(BUDGET).unwrap();
    first.prefill(&[0, 1]).unwrap();
    let saved = first.save();
    let mut second = a.session(BUDGET).unwrap();
    second.resume(&saved).unwrap();
    assert_eq!(second.position(), 2);
    assert_eq!(second.step(2).unwrap(), first.step(2).unwrap());
    assert_eq!(second.save(), first.save());
    let e = b.session(BUDGET).unwrap().resume(&saved).unwrap_err();
    assert!(e.to_string().contains("another model"), "{e}");
}

#[test]
fn sampling_is_seeded_and_follows_the_scores() {
    let scores = Scores::F64(vec![0.0, 3f64.ln(), f64::NEG_INFINITY]);
    let run = |seed| {
        let rule = Rule::Sample {
            temperature: 1.0,
            seed,
        };
        let mut choose = Choose::new(rule).unwrap();
        (0..4000)
            .map(|_| choose.pick(&scores).unwrap())
            .collect::<Vec<_>>()
    };
    let drawn = run(1);
    assert_eq!(drawn, run(1));
    assert_ne!(drawn, run(2));
    assert!(!drawn.contains(&2));
    let ones = drawn.iter().filter(|&&x| x == 1).count();
    // 3 in 4 expected; five standard deviations is 137
    assert!(ones.abs_diff(3000) < 137, "{ones}");
}

#[test]
fn scores_that_name_no_token_are_refused() {
    let mut greedy = Choose::new(Rule::Greedy).unwrap();
    for bad in [
        vec![],
        vec![f64::NAN, 1.0],
        vec![f64::INFINITY],
        vec![f64::NEG_INFINITY],
    ] {
        assert!(greedy.pick(&Scores::F64(bad)).is_err());
    }
    assert_eq!(greedy.pick(&Scores::F64(vec![2.0, 2.0])).unwrap(), 0);
    for temperature in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(Choose::new(Rule::Sample {
            temperature,
            seed: 0
        })
        .is_err());
    }
}

#[test]
fn the_result_to_choose_from_must_exist_and_be_real() {
    let (dir, _) = model("f64", false);
    let open = |name| ProgramModel::open(dir.path(), LIMITS, name, Kernels::at_least(Class::Exact));
    assert!(open("z").err().unwrap().to_string().contains("not \"z\""));
    assert!(open("n").err().unwrap().to_string().contains("integers"));
}
