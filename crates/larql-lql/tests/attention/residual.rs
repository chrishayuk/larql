//! `COMPARE RESIDUAL`, `PREVIOUS TOKEN`, `CAPTURE HEAD OUTPUT` and `WITH OUTPUT` / `WITH ZERO` on the small
//! container: the laws they must keep (a run compared with itself, the model's own head output put back, a
//! score that is the weight `ATTENTION` prints), and their refusals.

use crate::support::*;

/// The data rows of a `COMPARE RESIDUAL` table: `(layer, site, cosine, |a|, |b|, |a-b|)`.
fn rows(lines: &[String]) -> Vec<(String, String, String, f64, f64, f64)> {
    lines
        .iter()
        .filter_map(|l| {
            let w: Vec<&str> = l.split_whitespace().collect();
            let [layer, site, cosine, a, b, d] = w.as_slice() else {
                return None;
            };
            Some((
                layer.to_string(),
                site.to_string(),
                cosine.to_string(),
                a.parse().ok()?,
                b.parse().ok()?,
                d.parse().ok()?,
            ))
        })
        .collect()
}

/// `(head, score)` from a `PREVIOUS TOKEN` listing.
fn scores(lines: &[String]) -> Vec<(String, f64)> {
    lines[1..]
        .iter()
        .map(|l| {
            let mut w = l.split_whitespace();
            (
                w.next().unwrap().to_string(),
                w.next().unwrap().parse().unwrap(),
            )
        })
        .collect()
}

fn session_with_prompts(fixture: &Fixture) -> larql_lql::Session {
    let mut s = fixture.session();
    run(&mut s, &format!("LET p = \"{PROMPT}\";"));
    run(&mut s, &format!("LET donor = \"{DONOR}\";"));
    s
}

#[test]
fn a_run_compared_with_itself_agrees_at_every_site() {
    let fixture = Fixture::new();
    let mut s = session_with_prompts(&fixture);
    let lines = run(
        &mut s,
        "COMPARE RESIDUAL p, p AT POSITION 3 \
         SITES (embedding, post_attention, residual, attention.write, ffn.write);",
    );
    assert_eq!(lines[0], "p at 3 \"France\" vs p at 3 \"France\":");
    assert!(!has(&lines, "warning"), "{lines:?}");
    let table = rows(&lines);
    assert_eq!(table.len(), 1 + LAYERS * 4, "{lines:?}");
    assert_eq!(
        (table[0].0.as_str(), table[0].1.as_str()),
        ("-", "embedding")
    );
    for (_, _, cosine, a, b, d) in table {
        assert_eq!(cosine, "1.0000");
        assert_eq!((a, d), (b, 0.0));
    }
}

#[test]
fn two_runs_agree_until_the_word_that_differs_and_not_after_it() {
    let fixture = Fixture::new();
    let mut s = session_with_prompts(&fixture);
    // Before "France"/"red" the two prompts are the same tokens, so every site agrees.
    let before = run(&mut s, "COMPARE RESIDUAL p, donor AT POSITION 2;");
    for (_, _, cosine, _, _, d) in rows(&before) {
        assert_eq!((cosine.as_str(), d), ("1.0000", 0.0), "{before:?}");
    }
    // At "is" the token is the same, so the embedding agrees; what attention reads from "France" does not.
    let after = run(
        &mut s,
        "COMPARE RESIDUAL p, donor SITES (embedding, attention.write, residual);",
    );
    assert_eq!(after[0], "p at 4 \"is\" vs donor at 4 \"is\":");
    let changed = rows(&after);
    assert_eq!(changed[0].5, 0.0, "{after:?}");
    assert!(changed[1..].iter().any(|r| r.5 > 0.0), "{after:?}");
    // Only the listed layers are read.
    let one = run(
        &mut s,
        "COMPARE RESIDUAL p, donor LAYERS (1) SITES (ffn.write);",
    );
    let one = rows(&one);
    assert_eq!(one.len(), 1);
    assert_eq!(one[0].0, "1");
}

#[test]
fn different_positions_are_compared_with_a_warning() {
    let fixture = Fixture::new();
    let mut s = session_with_prompts(&fixture);
    let lines = run(&mut s, "COMPARE RESIDUAL p, \"The capital of France\";");
    assert_eq!(lines[0], "p at 4 \"is\" vs b at 3 \"France\":");
    assert!(
        lines[1].contains("warning: positions differ (4 vs 3)"),
        "{lines:?}"
    );
    let explicit = run(&mut s, "COMPARE RESIDUAL p, donor AT POSITIONS (3, 3);");
    assert!(!has(&explicit, "warning"), "{explicit:?}");
}

#[test]
fn compare_refuses_a_layer_or_position_the_run_does_not_have() {
    let fixture = Fixture::new();
    let mut s = session_with_prompts(&fixture);
    let err = refused(&mut s, "COMPARE RESIDUAL p, donor LAYERS (7);");
    assert!(err.contains("the program has 2 layers"), "{err}");
    let err = refused(&mut s, "COMPARE RESIDUAL p, donor AT POSITIONS (1, 9);");
    assert!(err.contains("position 9 is outside the prompt"), "{err}");
    let err = refused(&mut s, "COMPARE RESIDUAL p, nobody;");
    assert!(err.contains("no prompt named `nobody`"), "{err}");
}

#[test]
fn a_previous_token_score_at_a_position_is_the_weight_attention_prints() {
    let fixture = Fixture::new();
    let mut s = session_with_prompts(&fixture);
    let every = run(&mut s, "PREVIOUS TOKEN p AT POSITION 3 TOP 16;");
    assert_eq!(
        every[0],
        "p: 5 tokens; attention from 3 \"France\" to 2 \"of\", top 16 of 16 heads:"
    );
    let scores = scores(&every);
    assert_eq!(scores.len(), LAYERS * Q_HEADS);
    assert!(scores.windows(2).all(|w| w[0].1 >= w[1].1), "{every:?}");
    for (name, score) in &scores {
        let lines = run(
            &mut s,
            &format!("ATTENTION p HEAD {name} AT POSITION 3 TOP 4;"),
        );
        let weight = table(&lines)
            .into_iter()
            .find(|&(source, _)| source == 2)
            .map_or(0.0, |(_, w)| w);
        assert!((weight - score).abs() < 1e-9, "{name}: {weight} vs {score}");
    }
}

#[test]
fn previous_token_scores_from_position_two_on() {
    let fixture = Fixture::new();
    let mut s = session_with_prompts(&fixture);
    let lines = run(&mut s, "PREVIOUS TOKEN p TOP 3;");
    assert_eq!(
        lines[0],
        "p: 5 tokens; previous-token score (mean attention from each position d in 2-4 to d-1), top 3 of 16 heads:"
    );
    let scores = scores(&lines);
    assert_eq!(scores.len(), 3);
    assert!(
        scores.iter().all(|(_, s)| (0.0..=1.0).contains(s)),
        "{lines:?}"
    );
    let err = refused(&mut s, "PREVIOUS TOKEN \"The capital\";");
    assert!(err.contains("needs at least 3"), "{err}");
    let err = refused(&mut s, "PREVIOUS TOKEN p AT POSITION 0;");
    assert!(err.contains("position 0 has no previous token"), "{err}");
}

#[test]
fn a_heads_own_output_put_back_changes_nothing_and_a_donors_changes_what_is_read() {
    let fixture = Fixture::new();
    let mut s = session_with_prompts(&fixture);
    let taken = run(
        &mut s,
        "CAPTURE HEAD OUTPUT FROM p AT POSITION 3 HEADS (L0H0, L0H1) AS own;",
    );
    assert_eq!(
        taken,
        [format!(
            "own: 2 head output(s), {HEAD_DIM} wide, from L0H0, L0H1 at position 3"
        )]
    );
    run(
        &mut s,
        "CAPTURE HEAD OUTPUT FROM donor AT POSITION 3 HEADS (L0H0, L0H1) AS d;",
    );
    assert_eq!(
        run(&mut s, "SHOW CAPTURES;"),
        [
            "d    2 output(s): output L0H0@3, output L0H1@3  from prompt donor",
            "own  2 output(s): output L0H0@3, output L0H1@3  from prompt p",
        ]
    );
    let ask = "INFER p PROBE (\"Paris\", \"red\") WATCH L1H0 TOP 5";
    let base = run(&mut s, &format!("{ask};"));

    let own = run(&mut s, &format!("{ask} WITH OUTPUT own;"));
    assert_eq!(own[0], "with output own: L0H0@3 L0H1@3");
    assert_eq!(own[1..3], base[..], "{own:?}");
    assert_eq!(
        own[3],
        "head interventions: 2 declared, fired at 2 head-position(s)"
    );

    let donor = run(&mut s, &format!("{ask} WITH OUTPUT d;"));
    assert_ne!(watch_line(&base), watch_line(&donor));
    let one = run(&mut s, &format!("{ask} WITH OUTPUT d HEAD L0H1;"));
    assert_eq!(one[0], "with output d: L0H1@3");

    // A head output carries no position, so it may move.
    run(
        &mut s,
        "CAPTURE HEAD OUTPUT FROM p AT POSITION 1 HEAD L1H0 AS first;",
    );
    let moved = run(
        &mut s,
        "INFER p TOP 1 WITH OUTPUT first AT POSITIONS (2, 3);",
    );
    assert_eq!(moved[0], "with output first: L1H0@2,3");
    assert!(has(&moved, "fired at 2 head-position(s)"), "{moved:?}");
}

#[test]
fn a_zeroed_head_fires_where_asked_or_at_every_position_stepped() {
    let fixture = Fixture::new();
    let mut s = session_with_prompts(&fixture);
    let ask = "INFER p PROBE (\"Paris\") WATCH L1H0 TOP 5";
    let base = run(&mut s, &format!("{ask};"));
    let at = run(&mut s, &format!("{ask} WITH ZERO HEAD L0H0 AT POSITION 3;"));
    assert_eq!(at[0], "with zero: L0H0 at position 3");
    assert!(
        has(&at, "1 declared, fired at 1 head-position(s)"),
        "{at:?}"
    );
    assert_ne!(watch_line(&base), watch_line(&at));
    // Five prompt positions and the first generated token are stepped; the second is chosen, not stepped.
    let every = run(
        &mut s,
        "INFER p TOP 1 GENERATE 2 WITH ZERO HEADS (L0H0, L1H3);",
    );
    assert_eq!(every[0], "with zero: L0H0 L1H3 at every position");
    assert!(
        has(&every, "2 declared, fired at 12 head-position(s)"),
        "{every:?}"
    );
    // ATTENTION takes the same edits.
    let lines = run(&mut s, "ATTENTION p HEAD L1H0 WITH ZERO HEAD L0H0;");
    assert_eq!(lines[0], "with zero: L0H0 at every position");
}

#[test]
fn head_edits_refuse_the_wrong_capture_an_overlap_and_a_head_the_layer_lacks() {
    let fixture = Fixture::new();
    let mut s = session_with_prompts(&fixture);
    run(
        &mut s,
        "CAPTURE HEAD OUTPUT FROM p AT POSITION 3 HEAD L0H0 AS h;",
    );
    run(
        &mut s,
        "CAPTURE VALUES FROM p AT POSITION 3 HEAD L0H0 AS v;",
    );
    let err = refused(&mut s, "INFER p TOP 1 WITH OUTPUT v;");
    assert!(err.contains("holds cached rows, not head outputs"), "{err}");
    let err = refused(&mut s, "INFER p TOP 1 WITH VALUES h;");
    assert!(err.contains("holds head outputs, not cached rows"), "{err}");
    let err = refused(
        &mut s,
        "INFER p TOP 1 WITH OUTPUT h, ZERO HEAD L0H0 AT POSITION 3;",
    );
    assert!(err.contains("two head interventions share"), "{err}");
    let err = refused(&mut s, "INFER p TOP 1 WITH OUTPUT h HEAD L1H5;");
    assert!(err.contains("holds no output at those heads"), "{err}");
    let err = refused(&mut s, "INFER p TOP 1 WITH ZERO HEAD L0H8;");
    assert!(err.contains("layer 0 has 8 query heads"), "{err}");
    let err = refused(
        &mut s,
        "CAPTURE HEAD OUTPUT FROM p AT POSITION 9 HEAD L0H0 AS far;",
    );
    assert!(err.contains("position 9 is outside the prompt"), "{err}");
    run(&mut s, "LET taken = \"x\";");
    let err = refused(
        &mut s,
        "CAPTURE HEAD OUTPUT FROM p AT POSITION 1 HEAD L0H0 AS taken;",
    );
    assert!(err.contains("already names a prompt"), "{err}");
    run(
        &mut s,
        "CAPTURE HEAD OUTPUT FROM p AT POSITIONS (1, 2) HEAD L0H0 AS two;",
    );
    let err = refused(&mut s, "INFER p TOP 1 WITH OUTPUT two AT POSITION 3;");
    assert!(err.contains("more than one position"), "{err}");
}

#[test]
fn a_head_output_capture_round_trips_through_the_clis_file() {
    let fixture = Fixture::new();
    let mut s = session_with_prompts(&fixture);
    run(
        &mut s,
        "CAPTURE HEAD OUTPUT FROM donor AT POSITION 3 HEAD L0H0 AS d;",
    );
    let out = fixture.path("d.json");
    assert_eq!(
        run(&mut s, &format!("EXPORT CAPTURE d TO \"{}\";", q(&out))),
        [format!("d -> {} (1 output(s))", out.display())]
    );
    // The CLI's `--capture-heads-out` form: `{run_id, captures: [{layer, head, position, sha256, values}]}`.
    let file: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
    let entry = &file["captures"][0];
    assert_eq!(file["run_id"], "lql-capture-d");
    assert_eq!(
        (entry["layer"].as_u64(), entry["head"].as_u64()),
        (Some(0), Some(0))
    );
    assert_eq!(entry["values"].as_array().unwrap().len(), HEAD_DIM);

    run(
        &mut s,
        &format!("IMPORT CAPTURE again FROM \"{}\";", q(&out)),
    );
    let ask = "INFER p PROBE (\"Paris\") WATCH L1H0 TOP 5";
    let via_name = run(&mut s, &format!("{ask} WITH OUTPUT d;"));
    let via_file = run(&mut s, &format!("{ask} WITH OUTPUT again;"));
    assert_eq!(via_name[1..], via_file[1..]);

    let mut forged = file.clone();
    forged["captures"][0]["values"][0] = serde_json::json!(123.0);
    let bad = fixture.path("forged.json");
    std::fs::write(&bad, forged.to_string()).unwrap();
    let err = refused(&mut s, &format!("IMPORT CAPTURE f FROM \"{}\";", q(&bad)));
    assert!(
        err.contains("head output at layer 0 head 0 position 3 does not hash"),
        "{err}"
    );

    let neither = fixture.path("neither.json");
    std::fs::write(
        &neither,
        r#"{"run_id":"r","captures":[{"layer":0,"position":0,"sha256":"x","values":[]}]}"#,
    )
    .unwrap();
    let err = refused(
        &mut s,
        &format!("IMPORT CAPTURE n FROM \"{}\";", q(&neither)),
    );
    assert!(err.contains("name none of `kv_head`"), "{err}");
}
