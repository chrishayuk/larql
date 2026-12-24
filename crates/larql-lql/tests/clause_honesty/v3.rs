//! Clauses and answers on a VINDEX3 binding.

use larql_vindex::format::filenames::KNN_STORE_BIN;

use crate::support::*;

const GENERATE: &str = r#"INFER "[3]" GENERATE 8;"#;

fn ids(out: &str) -> Vec<u32> {
    let line = out
        .lines()
        .find_map(|line| line.trim_start().strip_prefix("ids:"))
        .expect("an ids line")
        .trim()
        .to_string();
    line.split(',')
        .filter(|id| !id.is_empty())
        .map(|id| id.parse().unwrap())
        .collect()
}

fn declare_stop(container: &std::path::Path, id: u32) {
    std::fs::write(
        container.join("generation_config.json"),
        serde_json::json!({"eos_token_id": id}).to_string(),
    )
    .unwrap();
}

#[test]
fn generation_stops_before_a_stop_token_the_container_declares() {
    let container = v3_container();
    let free = run(&mut bound(container.path()), GENERATE);
    // With no stop declared the reply says so, and does not say where the
    // container is: servers pass the note to their clients.
    assert!(free.contains("declares no end-of-sequence token"), "{free}");
    assert!(
        !free.contains(&container.path().display().to_string()),
        "{free}"
    );
    let free_ids = ids(&free);
    assert_eq!(free_ids.len(), 8);
    // The last id, so its first appearance is wherever the run first makes it.
    let stop = free_ids[7];
    let before = free_ids.iter().position(|id| *id == stop).unwrap();
    declare_stop(container.path(), stop);
    let mut session = bound(container.path());
    assert_eq!(ids(&run(&mut session, GENERATE)), free_ids[..before]);
}

#[test]
fn a_stepped_generation_stops_where_the_plain_one_does_and_says_what_it_skips() {
    let container = v3_container();
    let free = ids(&run(&mut bound(container.path()), GENERATE));
    declare_stop(container.path(), free[0]);
    let mut session = bound(container.path());
    insert(
        &mut session,
        ["[1]", "capital", "[7]"],
        "AT LAYER 0 MODE KNN",
    );
    let stepped = run(&mut session, r#"INFER "[3]" GENERATE 8 SCORE;"#);
    assert!(
        stepped.contains("not applied by a stepped INFER"),
        "{stepped}"
    );
    let plain = run(&mut session, GENERATE);
    assert!(plain.contains("not applied by GENERATE"), "{plain}");
    assert!(ids(&plain).is_empty(), "{plain}");
}

#[test]
fn a_declared_stop_the_tokenizer_lacks_is_named_and_the_others_still_stop() {
    let container = v3_container();
    let free = ids(&run(&mut bound(container.path()), GENERATE));
    declare_stop(container.path(), free[0]);
    std::fs::write(
        container.path().join("tokenizer_config.json"),
        serde_json::json!({"eos_token": "<no-such-token>"}).to_string(),
    )
    .unwrap();
    let out = run(&mut bound(container.path()), GENERATE);
    assert!(
        out.contains("declared stop(s) not honoured") && out.contains("<no-such-token>"),
        "{out}"
    );
    assert!(ids(&out).is_empty(), "{out}");
}

#[test]
fn a_tokenizer_that_stops_loading_fails_the_generation() {
    let container = v3_container();
    let mut session = bound(container.path());
    std::fs::write(container.path().join("tokenizer.json"), "not a tokenizer").unwrap();
    let err = refused(&mut session, GENERATE);
    assert!(err.contains("failed to resolve the stop tokens"), "{err}");
}

#[test]
fn a_corrupt_knn_store_is_an_error_not_an_empty_store() {
    let container = v3_container();
    std::fs::write(container.path().join(KNN_STORE_BIN), b"not a store").unwrap();
    let err = refused(
        &mut larql_lql::Session::new(),
        &format!("USE \"{}\";", lql_path(container.path())),
    );
    assert!(err.contains(KNN_STORE_BIN), "{err}");
}

#[test]
fn infer_refuses_what_a_container_does_not_run() {
    let container = v3_container();
    let mut session = bound(container.path());
    for (sql, clause) in [
        (r#"INFER "[3]" COMPARE;"#, "COMPARE"),
        (r#"INFER "[3]" GENERATE 2 ROUTE VERIFY;"#, "ROUTE"),
        (r#"EXPLAIN INFER "[3]" LAYERS 0-1;"#, "LAYERS"),
        (r#"EXPLAIN INFER "[3]" VERBOSE;"#, "VERBOSE"),
        (r#"EXPLAIN INFER "[3]" WITH ATTENTION;"#, "WITH ATTENTION"),
    ] {
        let err = refused(&mut session, sql);
        assert!(err.contains(clause), "{sql}: {err}");
    }
}

#[test]
fn route_verify_checks_the_entity_against_the_prompt() {
    let container = v3_container();
    let mut session = bound(container.path());
    insert(
        &mut session,
        ["[1]", "capital", "[7]"],
        "AT LAYER 0 MODE KNN",
    );
    // The legacy router matches the residual alone; the verified one also
    // needs the entity in the prompt, and this prompt does not name it.
    let prompt = "The capital of [2] is";
    let verified = run(&mut session, &format!(r#"INFER "{prompt}" ROUTE VERIFY;"#));
    assert!(!verified.contains("KNN override"), "{verified}");
}

#[test]
fn show_layers_lists_only_the_range_asked_for() {
    let container = v3_container();
    let mut session = bound(container.path());
    let rows = |out: &str| {
        out.lines()
            .filter(|line| {
                line.trim_start()
                    .starts_with(|c: char| c == 'L' || c.is_ascii_digit())
            })
            .filter(|line| !line.trim_start().starts_with("Layer"))
            .count()
    };
    let all = rows(&run(&mut session, "SHOW LAYERS;"));
    assert!(all > 1);
    assert_eq!(rows(&run(&mut session, "SHOW LAYERS 0-0;")), 1);
}

#[test]
fn explain_walk_honours_top_and_refuses_attention() {
    let container = v3_container();
    let mut session = bound(container.path());
    let mut hits = |rest: &str| {
        run(&mut session, &format!(r#"EXPLAIN WALK "[3]" {rest};"#))
            .lines()
            .filter(|line| line.starts_with('L'))
            .count()
    };
    let one = hits("LAYERS 0-0 TOP 1");
    assert_eq!(one, 1);
    assert_eq!(hits("LAYERS 0-0 TOP 3"), 3);
    // No label source is bound, so no hit has a relation to list.
    assert_eq!(hits("LAYERS 0-0 RELATIONS ONLY"), 0);
    let err = refused(&mut session, r#"EXPLAIN WALK "[3]" WITH ATTENTION;"#);
    assert!(err.contains("WITH ATTENTION"), "{err}");
}
