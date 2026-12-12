//! `larql lql --json` (`run_batch_json_in`) on the small container: one record per statement, the measuring
//! statements' numbers equal to what their text prints, the session statements' text kept, every other
//! statement refused, and captures that round-trip through their files to bit-identical numbers.

use larql_lql::{run_batch_json_in, Session};
use serde_json::Value;

use crate::support::*;

fn records(s: &mut Session, input: &str) -> (Vec<Value>, i32) {
    let outcome = run_batch_json_in(s, input);
    let records = outcome
        .lines
        .iter()
        .map(|l| serde_json::from_str(l).unwrap_or_else(|e| panic!("{l}: {e}")))
        .collect();
    (records, outcome.exit_code())
}

fn session(fixture: &Fixture) -> Session {
    let mut s = fixture.session();
    run(&mut s, &format!("LET p = \"{PROMPT}\";"));
    run(&mut s, &format!("LET donor = \"{DONOR}\";"));
    s
}

#[test]
fn each_statement_is_one_record_and_its_numbers_are_the_texts() {
    let fixture = Fixture::new();
    let mut s = session(&fixture);
    let (r, code) = records(
        &mut s,
        "LET q = \"The capital of France\"; INFER p TOP 3 PROBE (\"Paris\") WATCH L1H0; \
         PREVIOUS TOKEN p TOP 4; SHOW PROMPTS;",
    );
    assert_eq!(code, 0, "{r:?}");
    assert_eq!(r.len(), 4);
    assert_eq!(
        (r[0]["kind"].as_str(), r[0]["data"].is_null()),
        (Some("let"), true)
    );
    assert!(r[0]["lines"][0].as_str().unwrap().starts_with("q = "));

    let infer = &r[1];
    assert_eq!(infer["kind"], "infer");
    let data = &infer["data"];
    assert_eq!(data["prompt"]["name"], "p");
    assert_eq!(data["prompt"]["tokens"][3], "France");
    assert_eq!(data["position"], 4);
    assert!(data["sweep"].is_null());
    let run0 = &data["runs"][0];
    let lp = run0["probes"][0]["logprob"].as_f64().unwrap();
    let text: Vec<String> = infer["lines"]
        .as_array()
        .unwrap()
        .iter()
        .map(|l| l.as_str().unwrap().to_string())
        .collect();
    assert_eq!(
        format!("{:.3}", lp.exp()),
        format!("{:.3}", probe(&text, "Paris"))
    );
    assert_eq!(run0["top"].as_array().unwrap().len(), 3);
    assert!(run0["probes"][0]["rank"].as_u64().unwrap() >= 1);
    let weights = run0["watch"][0]["weights"].as_array().unwrap();
    assert_eq!(weights.len(), 5);
    let mass: f64 = weights.iter().map(|w| w.as_f64().unwrap()).sum();
    assert!((mass - 1.0).abs() < 1e-5, "{mass}");
    assert_eq!(run0["interventions"]["residual"]["declared"], 0);

    let prev = &r[2]["data"];
    assert_eq!(prev["heads"].as_array().unwrap().len(), 4);
    assert_eq!(prev["scored_positions"], serde_json::json!([2, 4]));
    let scores: Vec<f64> = prev["heads"]
        .as_array()
        .unwrap()
        .iter()
        .map(|h| h["score"].as_f64().unwrap())
        .collect();
    assert!(scores.windows(2).all(|w| w[0] >= w[1]), "{scores:?}");
    assert_eq!(r[3]["kind"], "show");
}

#[test]
fn a_reporting_session_runs_plain_infer_on_the_stepped_path() {
    let fixture = Fixture::new();
    let mut s = session(&fixture);
    let (r, _) = records(&mut s, "INFER p;");
    let run0 = &r[0]["data"]["runs"][0];
    assert_eq!(run0["top"].as_array().unwrap().len(), 5, "{r:?}");
    // And only for the batch: the session prints text again afterwards.
    assert!(has(
        &run(&mut s, "INFER p PROBE (\"Paris\");"),
        "p(\"Paris\")"
    ));
}

#[test]
fn a_statement_with_no_json_form_and_a_parse_error_are_failed_records() {
    let fixture = Fixture::new();
    let mut s = session(&fixture);
    let (r, code) = records(&mut s, "STATS; INFER; LET z = \"The\";");
    assert_eq!(code, 1);
    assert_eq!(r[0]["ok"], false);
    assert!(
        r[0]["error"]
            .as_str()
            .unwrap()
            .contains("STATS has no JSON form"),
        "{r:?}"
    );
    assert_eq!(r[1]["ok"], false);
    assert_eq!(
        r[2]["ok"], true,
        "a failure does not stop a statement that writes nothing"
    );
}

#[test]
fn a_batch_writes_nothing_after_a_failure() {
    let fixture = Fixture::new();
    let mut s = session(&fixture);
    run(
        &mut s,
        "CAPTURE RESIDUAL FROM donor AT POSITION 3 LAYER 0 AS d;",
    );
    let out = fixture.path("d.json");
    let (r, _) = records(
        &mut s,
        &format!("STATS; EXPORT CAPTURE d TO \"{}\";", q(&out)),
    );
    assert!(r[1]["error"]
        .as_str()
        .unwrap()
        .contains("a batch writes nothing after a failure"));
    assert!(!out.exists());
}

#[test]
fn a_swept_residual_edit_is_one_run_per_layer() {
    let fixture = Fixture::new();
    let mut s = session(&fixture);
    run(
        &mut s,
        "CAPTURE RESIDUAL FROM donor AT POSITION 3 LAYERS (0, 1) AS d;",
    );
    let (r, _) = records(&mut s, "INFER p PROBE (\"Paris\") WITH RESIDUAL d;");
    let data = &r[0]["data"];
    assert_eq!(data["sweep"]["edit"], "d");
    assert_eq!(data["sweep"]["layers"], serde_json::json!([0, 1]));
    let runs = data["runs"].as_array().unwrap();
    assert_eq!(runs.len(), 2);
    for (layer, run) in runs.iter().enumerate() {
        assert_eq!(run["layer"], layer);
        assert_eq!(
            run["interventions"]["residual"],
            serde_json::json!({"declared": 1, "fired": 1})
        );
    }
}

/// The probe's log-probability, as a JSON record carries it.
fn logprob(s: &mut Session, stmt: &str) -> f64 {
    let (r, code) = records(s, stmt);
    assert_eq!(code, 0, "{r:?}");
    r[0]["data"]["runs"][0]["probes"][0]["logprob"]
        .as_f64()
        .unwrap()
}

#[test]
fn captures_round_trip_through_their_files_bit_for_bit() {
    let fixture = Fixture::new();
    let mut s = session(&fixture);
    run(
        &mut s,
        "CAPTURE RESIDUAL FROM donor AT POSITION 3 LAYER 0 AS r;",
    );
    run(
        &mut s,
        "CAPTURE HEAD OUTPUT FROM donor AT POSITION 3 HEADS (L0H0, L1H2) AS h;",
    );
    let (rf, hf) = (fixture.path("r.json"), fixture.path("h.json"));
    run(&mut s, &format!("EXPORT CAPTURE r TO \"{}\";", q(&rf)));
    run(&mut s, &format!("EXPORT CAPTURE h TO \"{}\";", q(&hf)));
    run(&mut s, &format!("IMPORT CAPTURE r2 FROM \"{}\";", q(&rf)));
    run(&mut s, &format!("IMPORT CAPTURE h2 FROM \"{}\";", q(&hf)));
    let ask = "INFER p PROBE (\"Paris\")";
    let base = logprob(&mut s, &format!("{ask};"));
    let r = logprob(&mut s, &format!("{ask} WITH RESIDUAL r;"));
    assert_ne!(
        r, base,
        "the patch must change something for the round trip to mean anything"
    );
    assert_eq!(
        r.to_bits(),
        logprob(&mut s, &format!("{ask} WITH RESIDUAL r2;")).to_bits()
    );
    let h = logprob(&mut s, &format!("{ask} WITH OUTPUT h;"));
    assert_ne!(h, base);
    assert_eq!(
        h.to_bits(),
        logprob(&mut s, &format!("{ask} WITH OUTPUT h2;")).to_bits()
    );
}

#[test]
fn use_capture_and_a_failed_run_are_records_too() {
    let fixture = Fixture::new();
    let mut s = Session::new();
    let (r, code) = records(
        &mut s,
        &format!(
            "USE \"{}\"; LET p = \"{PROMPT}\"; \
             CAPTURE VALUES FROM p AT POSITION 2 HEAD L0H0 AS v; \
             CAPTURE HEAD OUTPUT FROM p AT POSITION 2 HEAD L0H0 AS h; \
             CAPTURE RESIDUAL FROM p AT POSITION 2 LAYER 0 AS r; SHOW CAPTURES; \
             INFER nosuch PROBE (\"Paris\");",
            q(&fixture.container)
        ),
    );
    let kinds: Vec<&str> = r
        .iter()
        .map(|x| x["kind"].as_str().unwrap_or("-"))
        .collect();
    assert_eq!(
        kinds,
        ["use", "let", "capture", "capture", "capture", "show", "-"],
        "{r:?}"
    );
    assert!(r[..6]
        .iter()
        .all(|x| x["ok"] == true && x["data"].is_null()));
    assert_eq!(r[6]["ok"], false);
    assert!(r[6]["error"].as_str().unwrap().contains("nosuch"), "{r:?}");
    assert_eq!(code, 1);
}
