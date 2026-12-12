//! `CAPTURE RESIDUAL` / `CAPTURE POST_ATTENTION` and `WITH RESIDUAL` on the small container: the model's own
//! residual put back changes nothing, the last layer's residual at the last position carries the donor's
//! prediction whole, earlier positions are untouched, a capture of several layers sweeps, and the refusals.

use crate::support::*;

fn session_with_prompts(fixture: &Fixture) -> larql_lql::Session {
    let mut s = fixture.session();
    run(&mut s, &format!("LET p = \"{PROMPT}\";"));
    run(&mut s, &format!("LET donor = \"{DONOR}\";"));
    s
}

/// The lines of one run of a sweep, without its indent.
fn block(lines: &[String], layer: usize) -> Vec<String> {
    let start = lines
        .iter()
        .position(|l| l == &format!("layer {layer}:"))
        .unwrap_or_else(|| panic!("no layer {layer} in {lines:?}"));
    lines[start + 1..]
        .iter()
        .take_while(|l| l.starts_with("  "))
        .map(|l| l[2..].to_string())
        .collect()
}

#[test]
fn the_models_own_residual_put_back_changes_nothing_at_any_layer() {
    let fixture = Fixture::new();
    let mut s = session_with_prompts(&fixture);
    let taken = run(
        &mut s,
        "CAPTURE RESIDUAL FROM p AT POSITION 3 LAYERS (0, 1) AS own;",
    );
    assert_eq!(
        taken,
        [format!(
            "own: 2 residual(s), {HIDDEN} wide, residual at layer 0,1 position 3"
        )]
    );
    assert_eq!(
        run(&mut s, "SHOW CAPTURES;"),
        ["own  2 residual(s): residual L0@3, residual L1@3  from prompt p"]
    );
    let ask = "INFER p PROBE (\"Paris\", \"red\") WATCH L1H0 TOP 5";
    let base = run(&mut s, &format!("{ask};"));
    let sweep = run(&mut s, &format!("{ask} WITH RESIDUAL own;"));
    assert_eq!(
        sweep[0],
        "sweep: one run per layer, the residual replaced at layer 0, 1"
    );
    for layer in 0..LAYERS {
        let lines = block(&sweep, layer);
        assert_eq!(lines[0], format!("with residual own: residual L{layer}@3"));
        assert_eq!(lines[1..3], base[..], "{sweep:?}");
        assert_eq!(lines[3], "residual interventions: 1 declared, 1 fired");
    }
}

#[test]
fn the_last_layers_residual_at_the_last_position_carries_the_donors_prediction() {
    let fixture = Fixture::new();
    let mut s = session_with_prompts(&fixture);
    run(
        &mut s,
        "CAPTURE RESIDUAL FROM donor AT POSITION 4 LAYER 1 AS last;",
    );
    let donor = run(&mut s, "INFER donor TOP 3 PROBE (\"Paris\", \"red\");");
    let patched = run(
        &mut s,
        "INFER p TOP 3 PROBE (\"Paris\", \"red\") WITH RESIDUAL last;",
    );
    assert_eq!(patched[0], "with residual last: residual L1@4");
    assert_eq!(patched[1..5], donor[..4], "{patched:?} vs {donor:?}");
}

#[test]
fn a_replaced_residual_changes_later_positions_and_not_earlier_ones() {
    let fixture = Fixture::new();
    let mut s = session_with_prompts(&fixture);
    run(
        &mut s,
        "CAPTURE RESIDUAL FROM donor AT POSITION 3 LAYER 0 AS d;",
    );
    let ask = "INFER p PROBE (\"Paris\") WATCH L1H0 TOP 5";
    let base = run(&mut s, &format!("{ask};"));
    let patched = run(&mut s, &format!("{ask} WITH RESIDUAL d;"));
    assert!(has(&patched, "residual interventions: 1 declared, 1 fired"));
    assert_ne!(watch_line(&base), watch_line(&patched));
    // Position 2 reads nothing from position 3.
    let at2 = "ATTENTION p HEAD L1H0 AT POSITION 2";
    let before = run(&mut s, &format!("{at2};"));
    let after = run(&mut s, &format!("{at2} WITH RESIDUAL d;"));
    assert_eq!(after[0], "with residual d: residual L0@3");
    assert_eq!(after[1..], before[..]);
}

#[test]
fn post_attention_is_kept_and_replaced_at_the_attention_site() {
    let fixture = Fixture::new();
    let mut s = session_with_prompts(&fixture);
    let taken = run(
        &mut s,
        "CAPTURE POST_ATTENTION FROM donor AT POSITION 3 LAYER 1 AS mid;",
    );
    assert_eq!(
        taken,
        [format!(
            "mid: 1 residual(s), {HIDDEN} wide, post_attention at layer 1 position 3"
        )]
    );
    let lines = run(&mut s, "INFER p TOP 1 WITH RESIDUAL mid AT POSITION 2;");
    assert_eq!(lines[0], "with residual mid: post_attention L1@2");
    assert!(has(&lines, "1 declared, 1 fired"), "{lines:?}");
}

#[test]
fn residual_edits_refuse_what_they_cannot_place() {
    let fixture = Fixture::new();
    let mut s = session_with_prompts(&fixture);
    run(
        &mut s,
        "CAPTURE RESIDUAL FROM donor AT POSITION 3 LAYERS (0, 1) AS two;",
    );
    run(
        &mut s,
        "CAPTURE RESIDUAL FROM donor AT POSITIONS (2, 3) LAYER 0 AS wide;",
    );
    run(
        &mut s,
        "CAPTURE HEAD OUTPUT FROM donor AT POSITION 3 HEAD L0H0 AS h;",
    );
    for (stmt, says) in [
        (
            "ATTENTION p HEAD L1H0 WITH RESIDUAL two;",
            "name one with RESIDUAL <capture> LAYER <n>",
        ),
        (
            "INFER p TOP 1 WITH RESIDUAL two, RESIDUAL two;",
            "two RESIDUAL edits each name several layers",
        ),
        (
            "INFER p TOP 1 WITH RESIDUAL two LAYER 0, RESIDUAL two LAYER 0;",
            "two interventions share",
        ),
        (
            "INFER p TOP 1 WITH RESIDUAL h;",
            "holds head outputs, not residuals",
        ),
        (
            "INFER p TOP 1 WITH OUTPUT two;",
            "holds residuals, not head outputs",
        ),
        (
            "INFER p TOP 1 WITH VALUES two;",
            "holds residuals, not cached rows",
        ),
        (
            "INFER p TOP 1 WITH RESIDUAL two LAYER 5;",
            "holds no residual at layer 5",
        ),
        (
            "INFER p TOP 1 WITH RESIDUAL wide AT POSITION 4;",
            "more than one position",
        ),
        (
            "INFER p TOP 1 WITH RESIDUAL two LAYER 0 AT POSITION 9;",
            "position 9 is outside the prompt",
        ),
        (
            "CAPTURE RESIDUAL FROM p AT POSITION 1 LAYERS (0, 7) AS r;",
            "the program has 2 layers",
        ),
        (
            "CAPTURE RESIDUAL FROM p AT POSITION 9 LAYER 0 AS r;",
            "position 9 is outside the prompt",
        ),
    ] {
        let err = refused(&mut s, stmt);
        assert!(err.contains(says), "{stmt}: {err}");
    }
    // One layer named from a several-layer capture runs once.
    let one = run(&mut s, "INFER p TOP 1 WITH RESIDUAL two LAYER 1;");
    assert_eq!(one[0], "with residual two: residual L1@3");
}

#[test]
fn a_residual_capture_round_trips_through_the_clis_file() {
    let fixture = Fixture::new();
    let mut s = session_with_prompts(&fixture);
    run(
        &mut s,
        "CAPTURE RESIDUAL FROM donor AT POSITION 3 LAYERS (0, 1) AS d;",
    );
    let out = fixture.path("d.json");
    assert_eq!(
        run(&mut s, &format!("EXPORT CAPTURE d TO \"{}\";", q(&out))),
        [format!("d -> {} (2 residual(s))", out.display())]
    );
    // The CLI's `--capture-out` form: `{run_id, captures: [{layer, site, position, sha256, values}]}`.
    let file: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
    assert_eq!(file["captures"][0]["site"], "ffn");
    assert_eq!(file["captures"][1]["layer"], 1);
    run(
        &mut s,
        &format!("IMPORT CAPTURE again FROM \"{}\";", q(&out)),
    );
    let ask = "INFER p PROBE (\"Paris\") WATCH L1H0 TOP 5";
    let via_name = run(&mut s, &format!("{ask} WITH RESIDUAL d LAYER 0;"));
    let via_file = run(&mut s, &format!("{ask} WITH RESIDUAL again LAYER 0;"));
    assert_eq!(via_name[1..], via_file[1..]);

    let mut forged = file.clone();
    forged["captures"][1]["values"][0] = serde_json::json!(123.0);
    let bad = fixture.path("forged.json");
    std::fs::write(&bad, forged.to_string()).unwrap();
    let err = refused(&mut s, &format!("IMPORT CAPTURE f FROM \"{}\";", q(&bad)));
    assert!(
        err.contains("residual at layer 1 ffn position 3 does not hash"),
        "{err}"
    );

    let mut odd = file;
    odd["captures"][0]["site"] = serde_json::json!("residual");
    let odd_path = fixture.path("odd.json");
    std::fs::write(&odd_path, odd.to_string()).unwrap();
    let err = refused(
        &mut s,
        &format!("IMPORT CAPTURE o FROM \"{}\";", q(&odd_path)),
    );
    assert!(err.contains("unknown site `residual`"), "{err}");
}

#[test]
fn watch_reads_several_heads_each_as_a_single_watch_would() {
    let fixture = Fixture::new();
    let mut s = session_with_prompts(&fixture);
    let one = |s: &mut larql_lql::Session, h: &str| {
        watch_line(&run(s, &format!("INFER p TOP 1 WATCH {h} TOP 5;")))
    };
    let (a, b) = (one(&mut s, "L0H1"), one(&mut s, "L1H0"));
    let both = run(&mut s, "INFER p TOP 1 WATCH (L0H1, L1H0) TOP 5;");
    let watched: Vec<&String> = both.iter().filter(|l| l.starts_with('L')).collect();
    assert_eq!(watched, [&a, &b]);

    let on = run(&mut s, "INFER p WATCH (L0H1, L1H0) SOURCE 2;");
    assert_eq!(on.len(), 2, "{on:?}");
    for (line, head) in on.iter().zip(["L0H1", "L1H0"]) {
        assert!(line.starts_with(&format!("{head} from 4 ")), "{line}");
        assert!(line.contains(":  on 2 "), "{line}");
    }
    let err = refused(&mut s, "INFER p WATCH (L0H1, L1H0) SOURCE 9;");
    assert!(err.contains("position 9 is outside the prompt"), "{err}");
}
