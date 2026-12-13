//! `LENS` and `COMPARE RESIDUAL … SITES (attention.head_write)` on the small container: the lens's last layer is
//! the run's own prediction, the heads' shares rebuild the attention write, and their refusals.

use larql_lql::{run_batch_json_in, Session};
use serde_json::Value;

use crate::support::*;

fn record(s: &mut Session, stmt: &str) -> Value {
    let outcome = run_batch_json_in(s, stmt);
    let r: Value = serde_json::from_str(&outcome.lines[0]).unwrap();
    assert_eq!(r["ok"], true, "{r}");
    r["data"].clone()
}

#[test]
fn the_lens_at_the_last_layer_is_the_runs_own_prediction() {
    let fixture = Fixture::new();
    let mut s = fixture.session();
    run(&mut s, &format!("LET p = \"{PROMPT}\";"));
    let lens = record(&mut s, "LENS p PROBE (\"Paris\", \"red\") TOP 2;");
    assert_eq!(lens["position"], 4);
    assert_eq!(lens["method"], "head-v1");
    let rows = lens["rows"].as_array().unwrap();
    assert_eq!(rows.len(), LAYERS);
    let infer = record(&mut s, "INFER p PROBE (\"Paris\", \"red\");");
    for (i, probe) in infer["runs"][0]["probes"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        let lens_lp = rows[LAYERS - 1]["probes"][i]["logprob"].as_f64().unwrap();
        assert_eq!(
            lens_lp.to_bits(),
            probe["logprob"].as_f64().unwrap().to_bits()
        );
        assert_eq!(rows[LAYERS - 1]["probes"][i]["rank"], probe["rank"]);
    }
    assert_eq!(rows[0]["top"].as_array().unwrap().len(), 2);

    // An earlier position is read from a run that stops there; later tokens cannot change it.
    let short = record(&mut s, "LENS \"The capital of\" PROBE (\"Paris\");");
    let at2 = record(&mut s, "LENS p AT POSITION 2 PROBE (\"Paris\");");
    assert_eq!(short["rows"], at2["rows"]);
    let text = run(&mut s, "LENS p AT POSITION 2 LAYERS (1) PROBE (\"Paris\");");
    assert!(text[0].starts_with("lens at 2 \"of\""), "{text:?}");
    assert_eq!(text.len(), 2);
    assert!(text[1].contains("| \"Paris\" p "), "{text:?}");
}

#[test]
fn the_lens_refuses_what_it_cannot_read() {
    let fixture = Fixture::new();
    let mut s = fixture.session();
    assert!(refused(&mut s, &format!("LENS \"{PROMPT}\" AT POSITION 9;")).contains("position"));
    assert!(refused(&mut s, &format!("LENS \"{PROMPT}\" LAYERS (0, 5);")).contains("layer 5"));
    let mut none = Session::new();
    assert!(!refused(&mut none, "LENS \"x\";").is_empty());
}

#[test]
fn each_heads_share_is_compared_and_the_shares_rebuild_the_write() {
    let fixture = Fixture::new();
    let mut s = fixture.session();
    let cmp = format!("COMPARE RESIDUAL \"{PROMPT}\", \"{DONOR}\" AT POSITION 4");
    let all = record(&mut s, &format!("{cmp} SITES (attention.head_write);"));
    let rows = all["rows"].as_array().unwrap();
    assert_eq!(rows.len(), LAYERS * Q_HEADS);
    assert!(rows
        .iter()
        .all(|r| r["write"] == true && r["site"] == "attention.head_write"));
    for law in all["head_sum_residual"].as_array().unwrap() {
        assert!(law["a"].as_f64().unwrap() < 1e-4, "{law}");
        assert!(law["b"].as_f64().unwrap() < 1e-4, "{law}");
    }
    // Position 3 differs, so position 4's heads read different values.
    assert!(rows.iter().any(|r| r["distance"].as_f64().unwrap() > 0.0));

    let one = record(
        &mut s,
        &format!("{cmp} LAYERS (1) SITES (attention.head_write) HEAD L1H3;"),
    );
    let one = one["rows"].as_array().unwrap();
    assert_eq!(one.len(), 1);
    assert_eq!(
        (one[0]["layer"].clone(), one[0]["head"].clone()),
        (1.into(), 3.into())
    );
    let same = rows
        .iter()
        .find(|r| r["layer"] == 1 && r["head"] == 3)
        .unwrap();
    assert_eq!(one[0]["distance"], same["distance"]);

    let text = run(
        &mut s,
        &format!("{cmp} LAYERS (0) SITES (attention.head_write) HEAD L0H1;"),
    );
    assert!(
        text.iter()
            .any(|l| l.trim_start().starts_with("0      L0H1")),
        "{text:?}"
    );

    let itself = record(
        &mut s,
        &format!("COMPARE RESIDUAL \"{PROMPT}\", \"{PROMPT}\" SITES (attention.head_write);"),
    );
    assert!(itself["rows"]
        .as_array()
        .unwrap()
        .iter()
        .all(|r| r["distance"] == 0.0));
}

#[test]
fn heads_outside_the_chosen_layers_or_without_the_site_are_refused() {
    let fixture = Fixture::new();
    let mut s = fixture.session();
    let cmp = format!("COMPARE RESIDUAL \"{PROMPT}\", \"{DONOR}\"");
    assert!(refused(
        &mut s,
        &format!("{cmp} LAYERS (0) SITES (attention.head_write) HEAD L1H0;")
    )
    .contains("add layer 1 to LAYERS"));
    assert!(refused(&mut s, &format!("{cmp} HEAD L1H0;")).contains("add it to SITES"));
    assert!(refused(
        &mut s,
        &format!("{cmp} SITES (attention.head_write) HEAD L0H99;")
    )
    .contains("99"));
}
