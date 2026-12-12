//! `CAPTURE SITE … MEAN`, `WITH SITE` and `INFER … SCORE` on the small container: the laws they keep (a mean over
//! one position is that position's own value, so putting it back changes nothing; a score at the last position is
//! the probe's log-probability), the counts they report, and their refusals.

use larql_lql::{parse, run_batch_json_in, Session};
use serde_json::Value;

use crate::support::*;

/// A one-token prompt: its mean over positions is its only position.
const ONE: &str = "TOKENS (5)";

fn records(s: &mut Session, input: &str) -> Vec<Value> {
    let outcome = run_batch_json_in(s, input);
    assert_eq!(outcome.exit_code(), 0, "{:?}", outcome.lines);
    outcome
        .lines
        .iter()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

fn run_record(record: &Value) -> &Value {
    &record["data"]["runs"][0]
}

fn session(fixture: &Fixture) -> Session {
    let mut s = fixture.session();
    run(&mut s, &format!("LET p = \"{PROMPT}\";"));
    run(&mut s, &format!("LET donor = \"{DONOR}\";"));
    s
}

#[test]
fn site_edits_and_mean_captures_parse_in_every_form() {
    for stmt in [
        "INFER p WITH SITE ffn.write LAYER 0 ZERO;",
        "INFER p WITH SITE attention.write LAYER 1 AT POSITION 2 ZERO;",
        "INFER p WITH SITE ffn.input LAYER 0 FROM EMBEDDING;",
        "INFER p WITH SITE ffn.input LAYER 1 FROM attention.input LAYER 1;",
        "INFER p WITH SITE ffn . input LAYER 1 AT POSITIONS (1, 2) FROM ffn.write LAYER 0;",
        "INFER p WITH SITE ffn.write LAYER 0 USING m, SITE attention.write LAYER 0 ZERO;",
        "CAPTURE SITE ffn.write LAYER 0 FROM (p, donor, TOKENS (1, 2)) MEAN AS m;",
        "INFER p SCORE;",
        "INFER p SCORE TARGETS (1, 2, 3) PROBE (\"x\") WITH SITE ffn.write LAYER 0 ZERO;",
    ] {
        parse(stmt).unwrap_or_else(|e| panic!("{stmt}: {e}"));
    }
    for (stmt, needle) in [
        (
            "INFER p WITH SITE ffn.output LAYER 0 ZERO;",
            "SITE expected a point",
        ),
        ("INFER p WITH SITE ffn.write ZERO;", "LAYER"),
        ("INFER p WITH SITE ffn.write LAYER 0;", "ZERO"),
        ("CAPTURE SITE ffn.write LAYER 0 FROM (p) AS m;", "MEAN"),
        ("CAPTURE SITE ffn.write LAYER 0 (p) MEAN AS m;", "FROM"),
        ("CAPTURE SITE ffn.write LAYER 0 FROM (p) MEAN m;", "AS"),
        ("INFER p WITH SITE 3 LAYER 0 ZERO;", "SITE expected a point"),
    ] {
        let e = parse(stmt).unwrap_err().to_string();
        assert!(e.contains(needle), "{stmt}: {e}");
    }
}

#[test]
fn a_mean_over_one_position_put_back_is_the_run_itself() {
    let fixture = Fixture::new();
    let mut s = session(&fixture);
    for site in [
        "ffn.write",
        "attention.write",
        "ffn.input",
        "attention.input",
    ] {
        let r = records(
            &mut s,
            &format!(
                "CAPTURE SITE {site} LAYER 1 FROM ({ONE}) MEAN AS m_{}; \
                 INFER {ONE} SCORE TARGETS (7) PROBE (\"Paris\"); \
                 INFER {ONE} SCORE TARGETS (7) PROBE (\"Paris\") WITH SITE {site} LAYER 1 USING m_{};",
                site.replace('.', "_"),
                site.replace('.', "_")
            ),
        );
        assert_eq!(r[0]["kind"], "capture");
        let (plain, patched) = (run_record(&r[1]), run_record(&r[2]));
        assert_eq!(plain["score"], patched["score"], "{site}");
        assert_eq!(plain["probes"], patched["probes"], "{site}");
        assert_eq!(patched["interventions"]["residual"]["declared"], 1);
        assert_eq!(patched["interventions"]["residual"]["fired"], 1);
    }
}

#[test]
fn a_score_at_the_last_position_is_the_probes_log_probability() {
    let fixture = Fixture::new();
    let mut s = session(&fixture);
    let r = records(
        &mut s,
        "INFER p PROBE (\"Paris\") SCORE; INFER TOKENS (1, 2, 3) SCORE TARGETS (9);",
    );
    let first = run_record(&r[0]);
    let probe = &first["probes"][0];
    let targets = first["score"]["targets"].as_array().unwrap();
    assert_eq!(
        targets.len(),
        first["score"]["logprobs"].as_array().unwrap().len()
    );
    let short = run_record(&r[1]);
    assert_eq!(short["score"]["targets"], serde_json::json!([9]));
    let lp = short["score"]["logprobs"][0].as_f64().unwrap();
    let bits = short["score"]["bits"].as_f64().unwrap();
    assert!((bits + lp / std::f64::consts::LN_2).abs() < 1e-12);
    // Scored on its own probe at the last position: SCORE TARGETS reads the same log-softmax PROBE does.
    let ids: Vec<u64> = r[0]["data"]["prompt"]["ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap())
        .collect();
    let mut targets: Vec<String> = ids[1..].iter().map(u64::to_string).collect();
    targets.push(probe["id"].to_string());
    let r = records(
        &mut s,
        &format!("INFER p SCORE TARGETS ({});", targets.join(", ")),
    );
    let last = run_record(&r[0])["score"]["logprobs"]
        .as_array()
        .unwrap()
        .last()
        .unwrap()
        .clone();
    assert_eq!(last, probe["logprob"]);
    let text = run(&mut s, "INFER p SCORE;");
    assert!(has(&text, "score: "), "{text:?}");
}

#[test]
fn site_edits_change_the_run_and_count_every_position() {
    let fixture = Fixture::new();
    let mut s = session(&fixture);
    let logprob = |s: &mut Session, with: &str| {
        let r = records(s, &format!("INFER p PROBE (\"Paris\"){with};"));
        run_record(&r[0])["probes"][0]["logprob"].as_f64().unwrap()
    };
    let plain = logprob(&mut s, "");
    for edit in [
        "SITE ffn.write LAYER 0 ZERO",
        "SITE ffn.input LAYER 0 FROM EMBEDDING",
        "SITE ffn.input LAYER 1 FROM attention.input LAYER 1",
        "SITE attention.input LAYER 1 AT POSITION 4 FROM ffn.write LAYER 0",
    ] {
        assert_ne!(plain, logprob(&mut s, &format!(" WITH {edit}")), "{edit}");
        let lines = run(&mut s, &format!("INFER p PROBE (\"Paris\") WITH {edit};"));
        let line = lines
            .iter()
            .find(|l| l.starts_with("residual interventions"))
            .unwrap();
        let counts: Vec<&str> = line
            .split_whitespace()
            .filter(|w| w.parse::<usize>().is_ok())
            .collect();
        assert_eq!(counts[0], counts[1], "{edit}: {line}");
        assert!(has(&lines, "with site "), "{lines:?}");
    }
    let lines = run(
        &mut s,
        "INFER p GENERATE 3 WITH SITE ffn.write LAYER 0 ZERO;",
    );
    assert!(
        has(&lines, "with site ffn.write L0 zero at 7 position(s)"),
        "{lines:?}"
    );
}

#[test]
fn a_site_mean_round_trips_through_its_file_and_a_tampered_one_is_refused() {
    let fixture = Fixture::new();
    let mut s = session(&fixture);
    let out = fixture.path("mean.json");
    run(
        &mut s,
        "CAPTURE SITE ffn.write LAYER 0 FROM (p, donor) MEAN AS m;",
    );
    let shown = run(&mut s, "SHOW CAPTURES;");
    assert!(
        has(&shown, "mean ffn.write L0 over 2 prompt(s)"),
        "{shown:?}"
    );
    run(&mut s, &format!("EXPORT CAPTURE m TO \"{}\";", q(&out)));
    run(
        &mut s,
        &format!("IMPORT CAPTURE back FROM \"{}\";", q(&out)),
    );
    let a = run(
        &mut s,
        "INFER p PROBE (\"Paris\") WITH SITE ffn.write LAYER 0 USING m;",
    );
    let b = run(
        &mut s,
        "INFER p PROBE (\"Paris\") WITH SITE ffn.write LAYER 0 USING back;",
    );
    assert_eq!(probe(&a, "Paris"), probe(&b, "Paris"));
    let mut file: Value = serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
    file["captures"][0]["values"][0] = serde_json::json!(123.0);
    let bad = fixture.path("bad.json");
    std::fs::write(&bad, file.to_string()).unwrap();
    let e = refused(&mut s, &format!("IMPORT CAPTURE t FROM \"{}\";", q(&bad)));
    assert!(e.contains("does not hash"), "{e}");
    file["captures"][0]["point"] = serde_json::json!("ffn.output");
    std::fs::write(&bad, file.to_string()).unwrap();
    let e = refused(&mut s, &format!("IMPORT CAPTURE u FROM \"{}\";", q(&bad)));
    assert!(e.contains("unknown point"), "{e}");
}

#[test]
fn what_a_site_edit_or_score_cannot_honour_is_refused() {
    let fixture = Fixture::new();
    let mut s = session(&fixture);
    run(&mut s, "CAPTURE SITE ffn.write LAYER 0 FROM (p) MEAN AS m;");
    run(
        &mut s,
        "CAPTURE RESIDUAL FROM p AT POSITION 1 LAYER 0 AS r;",
    );
    for (stmt, needle) in [
        (
            "INFER p WITH SITE ffn.write LAYER 1 USING m;",
            "is the mean of ffn.write L0",
        ),
        (
            "INFER p WITH SITE ffn.write LAYER 0 USING r;",
            "not a site mean",
        ),
        (
            "INFER p WITH SITE ffn.write LAYER 0 USING nothing;",
            "nothing",
        ),
        (
            "INFER p WITH SITE ffn.write LAYER 9 ZERO;",
            "the program has 2 layers",
        ),
        (
            "INFER p WITH SITE ffn.input LAYER 0 FROM ffn.write LAYER 9;",
            "the program has 2 layers",
        ),
        (
            "INFER p WITH SITE ffn.write LAYER 0 AT POSITION 40 ZERO;",
            "40",
        ),
        (
            "INFER p WITH SITE ffn.input LAYER 0 FROM ffn.write LAYER 1;",
            "has not executed",
        ),
        (
            "INFER p WITH SITE ffn.write LAYER 0 ZERO, SITE ffn.write LAYER 0 AT POSITION 1 ZERO;",
            "share",
        ),
        (
            "INFER p SCORE TARGETS (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11);",
            "one target per position",
        ),
        (
            "INFER p SCORE TARGETS (99999999);",
            "outside the vocabulary",
        ),
        (
            "CAPTURE SITE ffn.write LAYER 7 FROM (p) MEAN AS n;",
            "the program has 2 layers",
        ),
        ("CAPTURE SITE ffn.write LAYER 0 FROM (p) MEAN AS p;", "p"),
    ] {
        let e = refused(&mut s, stmt);
        assert!(e.contains(needle), "{stmt}: {e}");
    }
}

#[test]
fn a_probe_by_id_reads_what_the_probe_by_text_reads() {
    let fixture = Fixture::new();
    let mut s = session(&fixture);
    let r = records(&mut s, "INFER p PROBE (\"Paris\");");
    let by_text = &run_record(&r[0])["probes"][0];
    let id = by_text["id"].as_u64().unwrap();
    let r = records(&mut s, &format!("INFER p PROBE TOKENS ({id}, 3);"));
    let by_id = &run_record(&r[0])["probes"];
    assert_eq!(by_id[0]["id"], by_text["id"]);
    assert_eq!(by_id[0]["logprob"], by_text["logprob"]);
    assert_eq!(by_id.as_array().unwrap().len(), 2);
    let e = refused(&mut s, "INFER p PROBE TOKENS (99999999);");
    assert!(e.contains("outside the vocabulary"), "{e}");
}

#[test]
fn a_batch_splits_after_a_string_with_an_escaped_quote() {
    let fixture = Fixture::new();
    let mut s = fixture.session();
    let r = records(&mut s, r#"LET a = "x\";y"; LET b = "z"; SHOW PROMPTS;"#);
    assert_eq!(r.len(), 3, "{r:?}");
    let shown = r[2]["lines"][0].as_str().unwrap();
    assert!(shown.contains(r#"x\";y"#), "{shown}");
}

#[test]
fn a_write_computed_from_its_own_branch_is_the_run_and_its_parts_are_not() {
    let fixture = Fixture::new();
    let mut s = session(&fixture);
    let logprob = |s: &mut Session, with: &str| {
        let r = records(s, &format!("INFER p PROBE (\"Paris\") SCORE{with};"));
        let run = run_record(&r[0]);
        (
            run["probes"][0]["logprob"].clone(),
            run["score"]["bits"].clone(),
        )
    };
    let plain = logprob(&mut s, "");
    for own in [
        "FFN(ffn.input LAYER 1)",
        "FFN SHARED (ffn.input LAYER 1)",
        "FFN(attention.input LAYER 1 + attention.write LAYER 1)",
        "1 * FFN((ffn.input LAYER 1))",
    ] {
        assert_eq!(
            logprob(&mut s, &format!(" WITH SITE ffn.write LAYER 1 FROM {own}")),
            plain,
            "{own}"
        );
    }
    let additive = "FFN(attention.input LAYER 1) + FFN(attention.write LAYER 1) - FFN(ZERO)";
    assert_ne!(
        logprob(
            &mut s,
            &format!(" WITH SITE ffn.write LAYER 1 FROM {additive}")
        ),
        plain
    );
    let lines = run(
        &mut s,
        &format!("INFER p WITH SITE ffn.write LAYER 1 FROM {additive};"),
    );
    assert!(
        has(
            &lines,
            "from (ffn(attention.input L1) + ffn(attention.write L1) + -1*ffn(zero))"
        ),
        "{lines:?}"
    );
}

#[test]
fn a_value_expression_parses_and_refuses_what_it_cannot_mean() {
    for stmt in [
        "INFER p WITH SITE ffn.write LAYER 0 FROM FFN(EMBEDDING) - 0.5 * FFN SHARED (ZERO);",
        "INFER p WITH SITE ffn.input LAYER 1 FROM EMBEDDING + (attention.write LAYER 0 - ffn.write LAYER 0);",
    ] {
        parse(stmt).unwrap_or_else(|e| panic!("{stmt}: {e}"));
    }
    let e = parse("INFER p WITH SITE ffn.write LAYER 0 FROM 2 ZERO;").unwrap_err();
    assert!(e.to_string().contains('*'), "{e}");
    let fixture = Fixture::new();
    let mut s = session(&fixture);
    let e = refused(
        &mut s,
        "INFER p WITH SITE ffn.input LAYER 1 FROM FFN(EMBEDDING);",
    );
    assert!(e.contains("computes an ffn.write"), "{e}");
    let e = refused(
        &mut s,
        "INFER p WITH SITE ffn.write LAYER 0 FROM FFN(attention.input LAYER 1);",
    );
    assert!(e.contains("has not executed"), "{e}");
    let e = refused(
        &mut s,
        "INFER p WITH SITE ffn.write LAYER 0 FROM FFN(ffn.input LAYER 5);",
    );
    assert!(e.contains("the program has 2 layers"), "{e}");
}
