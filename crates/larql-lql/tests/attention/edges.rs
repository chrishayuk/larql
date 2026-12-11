//! `WITH EDGE` (GRAPH-EDGE-1): query heads executed as fixed positional edges. It parses into the sources it
//! names, runs at every position stepped and says what it skipped, moves the run in a way that depends on the
//! edge, and refuses what it cannot execute.

use crate::support::*;
use larql_lql::ast::{EdgeEdit, EdgeRuleRef, EdgeSourceRef, EdgeThen, Edit, HeadRef};
use larql_lql::{parse, run_batch_json_in, Statement};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

fn edits(source: &str) -> Vec<Edit> {
    match parse(source).unwrap_or_else(|e| panic!("{source}: {e}")) {
        Statement::Infer { analysis, .. } => analysis.edits,
        other => panic!("{source} parsed as {other:?}"),
    }
}

fn session_with_prompts(fixture: &Fixture) -> larql_lql::Session {
    let mut s = fixture.session();
    run(&mut s, &format!("LET p = \"{PROMPT}\";"));
    s
}

fn parse_error(source: &str) -> String {
    parse(source).map_or_else(|e| e.to_string(), |s| panic!("{source} parsed as {s:?}"))
}

#[test]
fn edge_parses_one_source_or_a_weighted_list() {
    let one = edits("INFER p TOP 1 WITH EDGE HEAD L4H11 OFFSET 1;");
    assert_eq!(
        one,
        vec![Edit::Edge(EdgeEdit {
            heads: vec![HeadRef { layer: 4, head: 11 }],
            sources: vec![(EdgeSourceRef::Offset(1), 1.0)],
            rules: vec![],
        })]
    );
    let mix = edits(
        "INFER p TOP 1 WITH EDGE HEADS (L0H0, L1H2) SOURCES (OFFSET 1 0.75, POSITION 0 0.25), ZERO HEAD L0H1;",
    );
    let Edit::Edge(edge) = &mix[0] else {
        panic!("{mix:?}")
    };
    assert_eq!(edge.heads.len(), 2);
    assert_eq!(
        edge.sources,
        vec![
            (EdgeSourceRef::Offset(1), 0.75),
            (EdgeSourceRef::Position(0), 0.25)
        ]
    );
    assert!(matches!(mix[1], Edit::Zero(_)));
    let pos = edits("INFER p TOP 1 WITH EDGE HEAD L0H0 POSITION 0;");
    assert!(
        matches!(&pos[0], Edit::Edge(e) if e.sources == vec![(EdgeSourceRef::Position(0), 1.0)])
    );
}

#[test]
fn edge_says_what_it_expected() {
    let err = parse_error("INFER p WITH EDGE OFFSET 1;");
    assert!(
        err.contains("after EDGE expected HEAD or HEADS, got OFFSET"),
        "{err}"
    );
    let err = parse_error("INFER p WITH EDGE HEADS (L0H0, L1H2) FIRST;");
    assert!(
        err.contains("after EDGE L0H0, L1H2 expected OFFSET, POSITION or SOURCES, got FIRST"),
        "{err}"
    );
    let err = parse_error("INFER p WITH EDGE HEAD L0H0 SOURCES (OFFSET 1);");
    assert!(
        err.contains("after OFFSET 1 expected a weight such as 0.5"),
        "{err}"
    );
    let err = parse_error("INFER p WITH EDGE HEAD L0H0 SOURCES (FIRST 1.0);");
    assert!(
        err.contains("after SOURCES ( expected OFFSET or POSITION, got FIRST"),
        "{err}"
    );
}

/// One `--json` record's `data.runs[0]`.
fn run_json(s: &mut larql_lql::Session, stmt: &str) -> Value {
    let outcome = run_batch_json_in(s, stmt);
    let record: Value = serde_json::from_str(&outcome.lines[0]).unwrap();
    assert_eq!(record["ok"], true, "{stmt}: {record}");
    record["data"]["runs"][0].clone()
}

fn logprobs(run: &Value) -> Vec<f64> {
    run["score"]["logprobs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect()
}

fn vector_sha256(values: &[f32]) -> String {
    let mut h = Sha256::new();
    h.update((values.len() as u64).to_le_bytes());
    for v in values {
        h.update(v.to_le_bytes());
    }
    format!("{:x}", h.finalize())
}

#[test]
fn an_edge_is_the_head_output_replaced_by_its_own_value_rows_at_full_precision() {
    let fixture = Fixture::new();
    let mut s = session_with_prompts(&fixture);
    // The rows L0H0 reads: its KV head's value rows at every prompt position. Nothing at layer 0 changes them.
    let vfile = fixture.path("v.json");
    run(
        &mut s,
        "CAPTURE VALUES FROM p AT POSITIONS (0, 1, 2, 3, 4) HEAD L0H0 AS v;",
    );
    run(&mut s, &format!("EXPORT CAPTURE v TO \"{}\";", q(&vfile)));
    let rows: Value = serde_json::from_str(&std::fs::read_to_string(&vfile).unwrap()).unwrap();
    let value_at = |p: u64| -> Vec<f32> {
        let entry = rows["captures"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["position"] == p && e["row"] == "value")
            .unwrap();
        entry["values"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect()
    };
    // OFFSET 1: position p reads p - 1; position 0 reads itself.
    let captures: Vec<Value> = (0..5u64)
        .map(|p| {
            let values = value_at(p.saturating_sub(1));
            json!({"layer": 0, "head": 0, "position": p, "sha256": vector_sha256(&values), "values": values})
        })
        .collect();
    let hfile = fixture.path("h.json");
    std::fs::write(
        &hfile,
        json!({"run_id": "edge-equivalence", "captures": captures}).to_string(),
    )
    .unwrap();
    run(&mut s, &format!("IMPORT CAPTURE h FROM \"{}\";", q(&hfile)));

    let ask = "INFER p TOP 3 SCORE";
    let base = run_json(&mut s, &format!("{ask};"));
    let edge = run_json(&mut s, &format!("{ask} WITH EDGE HEAD L0H0 OFFSET 1;"));
    let own = run_json(&mut s, &format!("{ask} WITH EDGE HEAD L0H0 OFFSET 0;"));
    let subst = run_json(&mut s, &format!("{ask} WITH OUTPUT h HEAD L0H0;"));

    // The edge is the substitution, to the last bit of every scored log-probability.
    let (e, r) = (logprobs(&edge), logprobs(&subst));
    assert_eq!(e.len(), 4);
    for (d, (a, b)) in e.iter().zip(&r).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "position {d}: edge {a} vs substitution {b}"
        );
    }
    assert_ne!(e, logprobs(&base), "an edge moved nothing");
    assert_ne!(e, logprobs(&own), "OFFSET 1 and OFFSET 0 ran the same");

    // Five positions stepped, one value row read at each, the head's query rows skipped at each; every key it could
    // see is unscored (1 + 2 + 3 + 4 + 5).
    let executed = &edge["interventions"]["edges"];
    assert_eq!(edge["interventions"]["edges"]["declared"], 1);
    assert_eq!(executed["fired"], 5);
    assert_eq!(executed["sources_read"], 5);
    assert_eq!(executed["keys_not_scored"], 15);
    let head_dim = value_at(0).len() as u64;
    assert_eq!(executed["q_rows_skipped"], 5 * head_dim);
    assert_eq!(base["interventions"]["edges"]["fired"], 0);
    // Every intervention record has the same shape, so a consumer can check declared against fired generically.
    for run in [&edge, &base] {
        for (kind, rec) in run["interventions"]
            .as_object()
            .expect("interventions is an object")
        {
            assert!(
                rec["declared"].is_u64() && rec["fired"].is_u64(),
                "{kind}: {rec}"
            );
        }
    }
}

#[test]
fn edges_on_several_heads_and_generated_positions_all_execute() {
    let fixture = Fixture::new();
    let mut s = session_with_prompts(&fixture);
    let both = run(
        &mut s,
        "INFER p TOP 1 GENERATE 2 WITH EDGE HEADS (L0H0, L1H3) SOURCES (OFFSET 1 0.5, POSITION 0 0.5);",
    );
    assert_eq!(
        both[0],
        "with edge: L0H0 L1H3 ← offset 1 ×0.5, position 0 ×0.5"
    );
    // Five prompt positions and the first generated token, two heads.
    assert!(
        has(&both, "edges: 2 declared, executed at 12 head-position(s)"),
        "{both:?}"
    );
    // An edge and a ctx_h intervention on another head of the same layer both apply.
    let mixed = run_json(
        &mut s,
        "INFER p TOP 1 WITH EDGE HEAD L0H0 OFFSET 1, ZERO HEAD L0H1;",
    );
    assert_eq!(mixed["interventions"]["edges"]["fired"], 5);
    assert_eq!(mixed["interventions"]["heads"]["fired"], 5);
}

#[test]
fn an_edge_refuses_what_it_cannot_execute() {
    let fixture = Fixture::new();
    let mut s = session_with_prompts(&fixture);
    let err = refused(&mut s, "INFER p TOP 1 WITH EDGE HEAD L0H8 OFFSET 1;");
    assert!(err.contains("layer 0 has 8 query heads"), "{err}");
    let err = refused(
        &mut s,
        "INFER p TOP 1 WITH EDGE HEAD L0H0 SOURCES (OFFSET 1 0.5);",
    );
    assert!(err.contains("sum to"), "{err}");
    let err = refused(
        &mut s,
        "INFER p TOP 1 WITH EDGE HEAD L0H0 OFFSET 1, EDGE HEAD L0H0 OFFSET 2;",
    );
    assert!(err.contains("two edges"), "{err}");
    let err = refused(
        &mut s,
        "INFER p TOP 1 WATCH L0H1 WITH EDGE HEAD L0H0 OFFSET 1;",
    );
    assert!(err.contains("no attention distribution"), "{err}");
}

#[test]
fn rules_parse_in_order_and_say_what_they_expected() {
    let e = edits(
        "INFER p TOP 1 WITH EDGE HEAD L4H11 OFFSET 1 WHEN TOKEN AT OFFSET 1 IN (198, 12) THEN DENSE \
         WHEN TOKEN AT OFFSET 2 IN (7) THEN SOURCES (OFFSET 2 0.5, POSITION 0 0.5);",
    );
    let Edit::Edge(edge) = &e[0] else {
        panic!("{e:?}")
    };
    assert_eq!(
        edge.rules,
        vec![
            EdgeRuleRef {
                offset: 1,
                tokens: vec![198, 12],
                then: EdgeThen::Dense
            },
            EdgeRuleRef {
                offset: 2,
                tokens: vec![7],
                then: EdgeThen::Sources(vec![
                    (EdgeSourceRef::Offset(2), 0.5),
                    (EdgeSourceRef::Position(0), 0.5)
                ])
            },
        ]
    );
    for (source, says) in [
        ("WHEN WORD", "after WHEN expected TOKEN"),
        ("WHEN TOKEN OFFSET 1", "after WHEN TOKEN expected AT"),
        ("WHEN TOKEN AT 1", "after WHEN TOKEN AT expected OFFSET"),
        (
            "WHEN TOKEN AT OFFSET 1 (3)",
            "after WHEN TOKEN AT OFFSET 1 expected IN",
        ),
        ("WHEN TOKEN AT OFFSET 1 IN (3) DENSE", "expected THEN"),
        (
            "WHEN TOKEN AT OFFSET 1 IN (3) THEN SKIP",
            "after THEN expected DENSE, OFFSET",
        ),
    ] {
        let err = parse_error(&format!("INFER p WITH EDGE HEAD L0H0 OFFSET 1 {source};"));
        assert!(err.contains(says), "{source}: {err}");
    }
}

#[test]
fn a_dense_rule_on_every_token_is_the_plain_run_and_is_counted() {
    let fixture = Fixture::new();
    let mut s = fixture.session();
    run(&mut s, "LET t = TOKENS (1, 2, 3, 4, 5);");
    let base = run_json(&mut s, "INFER t TOP 3 SCORE;");
    let all = run_json(
        &mut s,
        "INFER t TOP 3 SCORE WITH EDGE HEAD L0H0 OFFSET 1 WHEN TOKEN AT OFFSET 0 IN (1, 2, 3, 4, 5) THEN DENSE;",
    );
    for (a, b) in logprobs(&all).iter().zip(&logprobs(&base)) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    let executed = &all["interventions"]["edges"];
    assert_eq!(executed["fired"], 0);
    assert_eq!(executed["dense_fallbacks"], 5);
    // One position (the token 3) falls back; the other four run the edge, and the head keeps its key rows.
    let one = run_json(
        &mut s,
        "INFER t TOP 3 SCORE WITH EDGE HEAD L0H0 OFFSET 1 WHEN TOKEN AT OFFSET 0 IN (3) THEN DENSE;",
    );
    let executed = &one["interventions"]["edges"];
    assert_eq!(executed["fired"], 4);
    assert_eq!(executed["dense_fallbacks"], 1);
    assert_eq!(executed["k_rows_skipped"], 0);
    let lines = run(
        &mut s,
        "INFER t TOP 1 WITH EDGE HEAD L0H0 OFFSET 1 WHEN TOKEN AT OFFSET 0 IN (3) THEN OFFSET 2;",
    );
    assert_eq!(lines[0], "with edge: L0H0 ← offset 1 ×1, 1 rule(s)");
}
