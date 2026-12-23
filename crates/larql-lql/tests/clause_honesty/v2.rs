//! Clauses and answers on a VINDEX2 binding.

use crate::support::*;

#[test]
fn a_select_prints_the_columns_it_names_and_refuses_one_it_lacks() {
    let dir = v2_vindex();
    let mut session = bound(dir.path());
    insert(
        &mut session,
        ["[1]", "capital", "[7]"],
        "AT LAYER 1 MODE COMPOSE",
    );
    insert(
        &mut session,
        ["[2]", "capital", "[9]"],
        "AT LAYER 0 MODE COMPOSE",
    );
    let out = run(&mut session, "SELECT layer, target FROM EDGES LIMIT 50;");
    let header = out.lines().next().unwrap();
    assert!(
        header.contains("Layer") && header.contains("Token"),
        "{out}"
    );
    assert!(!header.contains("Feature"), "{out}");
    let err = refused(&mut session, "SELECT bogus FROM EDGES;");
    assert!(err.contains("bogus"), "{err}");
}

#[test]
fn select_orders_by_what_it_says_or_refuses() {
    let dir = v2_vindex();
    let mut session = bound(dir.path());
    insert(
        &mut session,
        ["[1]", "capital", "[7]"],
        "AT LAYER 1 MODE COMPOSE",
    );
    insert(
        &mut session,
        ["[2]", "capital", "[9]"],
        "AT LAYER 0 MODE COMPOSE",
    );
    let mut layers = |sql: &str| -> Vec<String> {
        run(&mut session, sql)
            .lines()
            .filter(|line| line.starts_with('L') && !line.starts_with("Layer"))
            .map(|line| line.split_whitespace().next().unwrap().to_string())
            .collect()
    };
    assert_eq!(
        layers("SELECT * FROM EDGES ORDER BY layer ASC;"),
        ["L0", "L1"]
    );
    assert_eq!(
        layers("SELECT * FROM EDGES ORDER BY layer DESC;"),
        ["L1", "L0"]
    );
    let err = refused(&mut session, "SELECT * FROM EDGES ORDER BY target;");
    assert!(err.contains("`target` is not a sort key"), "{err}");
}

#[test]
fn a_walk_or_trace_over_a_huge_layer_range_answers_for_the_layers_there_are() {
    let dir = v2_vindex();
    let mut session = bound(dir.path());
    for sql in [
        r#"WALK "[1]" LAYERS 0-4294967295;"#,
        r#"EXPLAIN WALK "[1]" LAYERS 0-4294967295;"#,
        r#"TRACE "[1]" DECOMPOSE LAYERS 0-4294967295;"#,
        "SHOW LAYERS 0-4294967295;",
    ] {
        run(&mut session, sql);
    }
}

#[test]
fn extract_refuses_the_selections_it_does_not_make() {
    let out = tempfile::tempdir().unwrap();
    let target = out.path().join("o.vindex");
    for (clause, named) in [
        ("COMPONENTS FFN_GATE", "COMPONENTS"),
        ("LAYERS 0-1", "LAYERS"),
    ] {
        let err = refused(
            &mut larql_lql::Session::new(),
            &format!(
                "EXTRACT MODEL \"m\" INTO \"{}\" {clause};",
                lql_path(&target)
            ),
        );
        assert!(err.contains(&format!("EXTRACT: {named}")), "{err}");
    }
    assert!(!target.exists());
}

#[test]
fn auto_extract_is_refused_by_name() {
    let dir = v2_vindex();
    let err = refused(
        &mut larql_lql::Session::new(),
        &format!("USE MODEL \"{}\" AUTO_EXTRACT;", lql_path(dir.path())),
    );
    assert!(err.contains("AUTO_EXTRACT is not supported"), "{err}");
}

#[test]
fn show_entities_reports_the_total_it_found_not_the_limit() {
    let dir = v2_vindex();
    let mut session = bound(dir.path());
    let out = run(&mut session, "SHOW ENTITIES LIMIT 40;");
    assert!(!out.contains("40 total"), "{out}");
}

/// Give the vindex bands of its own: knowledge is layer 1 alone.
fn declare_bands(vindex: &std::path::Path) {
    let index = vindex.join(larql_vindex::format::filenames::INDEX_JSON);
    let mut config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&index).unwrap()).unwrap();
    config["layer_bands"] =
        serde_json::json!({"syntax": [0, 0], "knowledge": [1, 1], "output": [1, 1]});
    std::fs::write(&index, config.to_string()).unwrap();
}

/// Enough composed facts on both layers that a residual's nearest features
/// hold some with a record.
fn seed(session: &mut larql_lql::Session) {
    for (i, target) in ["Alpha", "Bravo", "Charlie", "Delta", "Echo", "Foxtrot"]
        .iter()
        .enumerate()
    {
        for layer in 0..2 {
            insert(
                session,
                [&format!("[{i}]"), &format!("rel{i}x{layer}"), target],
                &format!("AT LAYER {layer} MODE COMPOSE"),
            );
        }
    }
}

#[test]
fn a_band_is_the_layers_the_vindex_declares() {
    let dir = v2_vindex();
    declare_bands(dir.path());
    let mut session = bound(dir.path());
    seed(&mut session);

    // Only layer 1 is the knowledge band, so each seeded token counts once.
    let relations = run(&mut session, "SHOW RELATIONS RAW;");
    assert!(relations.contains("(L1-1)"), "{relations}");
    let alpha = relations.lines().find(|line| line.starts_with("Alpha"));
    let count = alpha.and_then(|line| line.split_whitespace().nth(1));
    assert_eq!(count, Some("1"), "{relations}");
    let stats = run(&mut session, "STATS;");
    assert!(!stats.contains("L14-27"), "{stats}");

    let mut layers = |band: &str| -> Vec<String> {
        run(
            &mut session,
            &format!(r#"EXPLAIN WALK "[1]" {band} TOP 1000;"#),
        )
        .lines()
        .filter_map(|line| line.split_once(':').map(|(layer, _)| layer.to_string()))
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect()
    };
    assert_eq!(layers(""), ["L0", "L1"]);
    assert_eq!(layers("KNOWLEDGE"), ["L1"]);
    assert_eq!(layers("SYNTAX"), ["L0"]);
}

#[test]
fn show_layers_counts_what_the_vindex_on_disk_holds() {
    // The heap-only accessors printed 0 features for every loaded vindex.
    let dir = v2_vindex();
    let mut session = bound(dir.path());
    seed(&mut session);
    let out = run(&mut session, "SHOW LAYERS 1-1;");
    let row: Vec<&str> = out.lines().last().unwrap().split_whitespace().collect();
    assert_eq!(row[0], "L1", "{out}");
    assert_ne!(row[1], "0", "{out}");
    assert_eq!(row[2], "6", "{out}");
}

#[test]
fn explain_infer_answers_for_the_layers_asked_for() {
    let dir = v2_vindex();
    let mut session = bound(dir.path());
    seed(&mut session);
    let mut has = |layer: &str, rest: &str| {
        run(
            &mut session,
            &format!(r#"EXPLAIN INFER "[1]" {rest} TOP 1000;"#),
        )
        .lines()
        .any(|line| line.trim_start().starts_with(layer))
    };
    assert!(has("L 1:", ""));
    assert!(has("L 1:", "LAYERS 1-1"));
    assert!(!has("L 1:", "LAYERS 0-0"));
}

#[test]
fn trace_answers_for_the_first_token_of_its_answer_or_refuses() {
    let dir = v2_vindex();
    let mut session = bound(dir.path());
    let out = run(&mut session, r#"TRACE "[1]" FOR "[3]";"#);
    assert!(out.contains("Answer trajectory for '[3]'"), "{out}");
    let err = refused(&mut session, r#"TRACE "";"#);
    assert!(err.contains("empty prompt"), "{err}");
}
