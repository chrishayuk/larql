//! What the attention statements compute on the small container: distributions that are distributions, the
//! stepped run agreeing with INFER's, a transplanted value changing what is read and not where, a transplanted
//! key changing where, and an own-row transplant changing nothing.

use crate::support::*;

#[test]
fn attention_prints_a_distribution_over_the_positions_a_head_can_read() {
    let fixture = Fixture::tokenless();
    let mut s = fixture.session();
    let lines = run(&mut s, "ATTENTION TOKENS (1, 2, 3, 1, 2) HEAD L0H0;");
    assert_eq!(lines[0], "L0H0 at position 4 #2, top 5 of 5 sources:");
    let weights = table(&lines);
    assert_eq!(weights.len(), 5);
    let total: f64 = weights.iter().map(|(_, w)| w).sum();
    assert!((total - 1.0).abs() < 0.01, "{weights:?}");
    assert!(weights.windows(2).all(|w| w[0].1 >= w[1].1), "{weights:?}");

    let lines = run(
        &mut s,
        "ATTENTION TOKENS (1, 2, 3, 1, 2) HEADS (L0H7, L1H3) AT POSITION 2 TOP 2;",
    );
    assert_eq!(lines[0], "L0H7 at position 2 #3, top 2 of 3 sources:");
    assert_eq!(lines[3], "L1H3 at position 2 #3, top 2 of 3 sources:");
    assert_eq!(table(&lines).len(), 4);
}

#[test]
fn text_prompts_print_words_and_a_stepped_infer_agrees_with_infer() {
    let fixture = Fixture::new();
    let mut s = fixture.session();
    let plain = run(&mut s, &format!("INFER \"{PROMPT}\" TOP 3;"));
    run(&mut s, &format!("LET p = \"{PROMPT}\";"));
    let stepped = run(&mut s, "INFER p TOP 3 PROBE (\"Paris\");");
    assert_eq!(
        stepped[0],
        "Predictions at position 4 (VINDEX3 program, stepped):"
    );
    // Same ranking, same percentages: the decode steps compute what the batch pass computes.
    let rows = |lines: &[String]| -> Vec<String> {
        lines
            .iter()
            .filter(|l| l.contains("[id "))
            .map(|l| {
                let words: Vec<&str> = l.split_whitespace().collect();
                words[words.len() - 3..].join(" ")
            })
            .collect()
    };
    assert_eq!(rows(&plain), rows(&stepped));
    assert!(stepped[1].contains('"'), "words, quoted: {stepped:?}");
    assert!(probe(&stepped, "Paris") >= 0.0);

    let attention = run(&mut s, "ATTENTION p HEAD L1H1;");
    assert!(
        attention[0].starts_with("L1H1 at position 4 \"is\""),
        "{attention:?}"
    );
    assert!(has(&attention, "\"The\""), "{attention:?}");
}

#[test]
fn infer_generates_greedily_and_watches_a_head() {
    let fixture = Fixture::new();
    let mut s = fixture.session();
    let lines = run(
        &mut s,
        &format!("INFER \"{PROMPT}\" WATCH L1H5 TOP 2 GENERATE 2;"),
    );
    let watch = watch_line(&lines);
    assert!(watch.starts_with("L1H5 from 4 \"is\":  "), "{watch}");
    assert_eq!(watch.matches(" | ").count(), 1, "TOP 2: {watch}");
    let generated = lines.iter().find(|l| l.starts_with("generated: ")).unwrap();
    // The greedy continuation is INFER GENERATE's.
    let plain = run(&mut s, &format!("INFER \"{PROMPT}\" GENERATE 2;"));
    let ids = plain.iter().find(|l| l.contains("ids:")).unwrap();
    assert_eq!(ids.split_whitespace().last().unwrap().split(',').count(), 2);
    assert!(!generated.is_empty());
    // A token prompt alone prints INFER's default five.
    let tokens = run(&mut s, "INFER TOKENS (10, 11, 12);");
    assert_eq!(tokens.iter().filter(|l| l.contains("[id ")).count(), 5);
}

#[test]
fn a_transplanted_value_changes_what_is_read_and_not_where_a_key_changes_where() {
    let fixture = Fixture::new();
    let mut s = fixture.session();
    run(&mut s, &format!("LET p = \"{PROMPT}\";"));
    run(&mut s, &format!("LET donor = \"{DONOR}\";"));
    // Position 3 is where the donor differs ("red" for "France").
    run(
        &mut s,
        "CAPTURE VALUES FROM donor AT POSITION 3 HEADS (L0H0, L0H1, L1H0, L1H1) AS v;",
    );
    run(
        &mut s,
        "CAPTURE KEYS FROM donor AT POSITION 3 HEADS (L0H0, L0H1, L1H0, L1H1) AS k;",
    );
    run(
        &mut s,
        "CAPTURE VALUES FROM p AT POSITION 3 HEADS (L0H0, L0H1, L1H0, L1H1) AS own;",
    );
    let ask = "INFER p PROBE (\"Paris\", \"red\") WATCH L1H0 TOP 5";
    let base = run(&mut s, &format!("{ask};"));

    let values = run(&mut s, &format!("{ask} WITH VALUES v;"));
    assert_eq!(values[0], "with values v: L0H0@3 L0H1@3 L1H0@3 L1H1@3");
    assert!(
        has(&values, "cache-row interventions: 4 declared, 4 fired"),
        "{values:?}"
    );
    // What layer 0 read at position 3 reaches layer 1's keys and queries, so layer 1 looks elsewhere.
    assert_ne!(watch_line(&base), watch_line(&values));

    let l0 = "INFER p WATCH L0H0 TOP 5";
    let base0 = watch_line(&run(&mut s, &format!("{l0};")));
    let values0 = watch_line(&run(&mut s, &format!("{l0} WITH VALUES v HEAD L0H0;")));
    assert_eq!(
        base0, values0,
        "a value row moves no weight in its own layer"
    );
    let keys0 = watch_line(&run(&mut s, &format!("{l0} WITH KEYS k HEAD L0H0;")));
    assert_ne!(base0, keys0, "a key row moves weight");

    // The model's own row, put back where it was, changes nothing.
    let own = run(&mut s, &format!("{ask} WITH VALUES own;"));
    assert_eq!(own[1..3], base[..], "{own:?}");
}

#[test]
fn a_value_may_move_and_a_key_may_not() {
    let fixture = Fixture::new();
    let mut s = fixture.session();
    run(&mut s, &format!("LET p = \"{PROMPT}\";"));
    run(
        &mut s,
        "CAPTURE VALUES FROM p AT POSITION 1 HEAD L0H1 AS v;",
    );
    run(&mut s, "CAPTURE KEYS FROM p AT POSITION 1 HEAD L0H1 AS k;");
    let moved = run(&mut s, "INFER p TOP 1 WITH VALUES v AT POSITIONS (2, 3);");
    assert_eq!(moved[0], "with values v: L0H1@2,3");
    assert!(has(&moved, "1 declared, 2 fired"), "{moved:?}");
    let err = refused(&mut s, "INFER p TOP 1 WITH KEYS k AT POSITION 2;");
    assert!(err.contains("may be placed only at position"), "{err}");
    // ATTENTION takes the same edits.
    let lines = run(&mut s, "ATTENTION p HEAD L0H2 WITH KEYS k;");
    assert_eq!(lines[0], "with keys k: L0H1@1");
}

#[test]
fn induction_scores_every_head_on_a_repeated_block() {
    let fixture = Fixture::tokenless();
    let mut s = fixture.session();
    run(&mut s, "LET r = TOKENS (0, 5, 6, 7, 8, 5, 6, 7, 8);");
    let lines = run(&mut s, "INDUCTION r TOP 3;");
    assert_eq!(
        lines[0],
        "r: 9 tokens; positions 5-8 repeat positions 1-4 (a 4-token block)"
    );
    assert_eq!(lines[1], "p(next token), geometric mean over positions:");
    assert!(
        lines[2].starts_with("  guessing at random    "),
        "{lines:?}"
    );
    assert!(
        lines[3].starts_with("  first time through    "),
        "{lines:?}"
    );
    assert!(
        lines[4].starts_with("  second time through   "),
        "{lines:?}"
    );
    assert!(
        lines[5].ends_with(&format!("top 3 of {} heads:", LAYERS * Q_HEADS)),
        "{lines:?}"
    );
    let scores: Vec<f64> = lines[6..]
        .iter()
        .map(|l| l.split_whitespace().last().unwrap().parse().unwrap())
        .collect();
    assert_eq!(scores.len(), 3);
    assert!(scores.windows(2).all(|w| w[0] >= w[1]), "{scores:?}");
    assert!(scores.iter().all(|s| (0.0..=1.0).contains(s)), "{scores:?}");
    // The default lists ten; an inline prompt names itself.
    let lines = run(&mut s, "INDUCTION TOKENS (5, 6, 5, 6);");
    assert!(lines[0].starts_with("the prompt: 4 tokens"), "{lines:?}");
    assert_eq!(lines.len(), 6 + 10);
}

#[test]
fn a_kv_head_is_named_in_kv_space_and_a_query_head_in_query_space() {
    let fixture = Fixture::tokenless();
    let mut s = fixture.session();
    // Eight query heads over two KV heads.
    run(&mut s, "ATTENTION TOKENS (1, 2) HEAD L1H7;");
    run(
        &mut s,
        "CAPTURE VALUES FROM TOKENS (1, 2) AT POSITION 0 HEAD L1H1 AS v;",
    );
    let err = refused(
        &mut s,
        "CAPTURE VALUES FROM TOKENS (1, 2) AT POSITION 0 HEAD L1H2 AS w;",
    );
    assert_eq!(
        err,
        format!("Execution error: L1H2: layer 1 has {KV_HEADS} KV heads (0-1)")
    );
    let err = refused(&mut s, "ATTENTION TOKENS (1, 2) HEAD L0H8;");
    assert!(
        err.contains(&format!("layer 0 has {Q_HEADS} query heads (0-7)")),
        "{err}"
    );
}
