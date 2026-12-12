//! A tiny way to write programs in tests.
#![allow(dead_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use larql_program::ir::Declaration;
use larql_program::{admit, Admitted, Budget, Limits, ProgramError, Tensor, Value};
use serde_json::{json, Value as Json};

pub const LIMITS: Limits = Limits {
    elements: 1 << 16,
    statements: 1000,
    depth: 6,
};
pub const BUDGET: Budget = Budget {
    work_per_step: 1 << 20,
};

/// `let = op(in)`, names separated by spaces.
pub fn s(out: &str, mut op: Json, args: &str) -> Json {
    op["let"] = json!(out.split_whitespace().collect::<Vec<_>>());
    op["in"] = json!(args.split_whitespace().collect::<Vec<_>>());
    op
}
pub fn op(name: &str) -> Json {
    json!({ "op": name })
}
pub fn lit(dtype: &str, value: &str) -> Json {
    json!({ "op": "const", "dtype": dtype, "value": value })
}
pub fn call(def: &str) -> Json {
    json!({ "op": "call", "def": def })
}
pub fn define(params: &str, body: Vec<Json>, returns: &str) -> Json {
    json!({
        "params": params.split_whitespace().collect::<Vec<_>>(),
        "body": body,
        "returns": returns.split_whitespace().collect::<Vec<_>>(),
    })
}

/// A program with one `step` that takes `x` below 100 and returns `y`.
pub fn declaration(body: Vec<Json>, definitions: Json, operands: Json) -> Json {
    json!({
        "program": {
            "definitions": definitions,
            "entries": { "step": {
                "input": { "name": "x", "below": 100 }, "body": body, "returns": ["y"]
            }},
        },
        "numerics": { "order": "ascending", "authority": "this test", "tolerance": "0" },
        "operands": operands,
    })
}

pub fn parse(json: &Json) -> Result<Declaration, String> {
    serde_json::from_value(json.clone()).map_err(|e| e.to_string())
}
pub fn admitted(json: &Json) -> Admitted {
    admit(parse(json).unwrap(), LIMITS).unwrap()
}
/// Why it is refused, by the parser or by admission.
pub fn refusal(json: &Json) -> String {
    match parse(json) {
        Err(e) => e,
        Ok(d) => admit(d, LIMITS).expect_err("refused").to_string(),
    }
}
pub fn bound<const N: usize>(pairs: [(&str, Tensor); N]) -> BTreeMap<String, Value> {
    pairs
        .into_iter()
        .map(|(k, v)| (k.to_string(), Arc::new(v)))
        .collect()
}
pub fn is_limit(e: &ProgramError) -> bool {
    matches!(e, ProgramError::Limit(_))
}
