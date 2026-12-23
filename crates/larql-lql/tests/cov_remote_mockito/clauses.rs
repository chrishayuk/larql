//! Clauses a remote session honours reach the request body; the rest are
//! refused by name before anything is sent.

use super::*;
use mockito::Matcher;

/// Statement, and the clause its refusal must name.
const REFUSED: &[(&str, &str)] = &[
    (r#"DESCRIBE "France" AT LAYER 3;"#, "AT LAYER"),
    (r#"DESCRIBE "France" RELATIONS ONLY;"#, "RELATIONS ONLY"),
    (r#"WALK "p" MODE HYBRID;"#, "MODE HYBRID"),
    (r#"WALK "p" MODE DENSE;"#, "MODE DENSE"),
    (r#"WALK "p" COMPARE;"#, "COMPARE"),
    (r#"INFER "p" ROUTE VERIFY;"#, "ROUTE VERIFY"),
    ("SHOW RELATIONS AT LAYER 3;", "AT LAYER"),
    (
        r#"INSERT INTO EDGES (entity, relation, target) VALUES ("a", "b", "c") MODE COMPOSE;"#,
        "MODE COMPOSE",
    ),
    ("SELECT * FROM FEATURES WHERE layer = 0;", "FROM FEATURES"),
    ("SELECT * FROM ENTITIES;", "FROM ENTITIES"),
    (
        r#"SELECT * FROM EDGES NEAREST TO "France" AT LAYER 3;"#,
        "NEAREST TO",
    ),
    ("SELECT layer, target FROM EDGES;", "a field list"),
    (r#"EXPLAIN INFER "p" LAYERS 0-1;"#, "LAYERS"),
    (r#"EXPLAIN INFER "p" VERBOSE;"#, "VERBOSE"),
    (r#"EXPLAIN WALK "p" KNOWLEDGE;"#, "a layer band"),
    (r#"EXPLAIN WALK "p" VERBOSE;"#, "VERBOSE"),
    (r#"EXPLAIN WALK "p" RELATIONS ONLY;"#, "RELATIONS ONLY"),
    (r#"EXPLAIN WALK "p" WITH ATTENTION;"#, "WITH ATTENTION"),
];

#[test]
fn a_clause_no_endpoint_takes_is_refused_by_name_before_sending() {
    let (mut server, mut session) = connect();
    let get = server
        .mock(
            "GET",
            Matcher::Regex("^/v1/(describe|walk|relations)".into()),
        )
        .expect(0)
        .create();
    let post = server.mock("POST", Matcher::Any).expect(0).create();
    for (sql, clause) in REFUSED {
        let err = run(&mut session, sql).expect_err(sql);
        assert!(
            err.contains(clause) && err.contains("not supported on a remote backend"),
            "{sql}: {err}"
        );
    }
    get.assert();
    post.assert();
}

#[test]
fn select_sends_its_order_and_an_order_the_server_lacks_is_refused() {
    let (mut server, mut session) = connect();
    for (clause, order_by, order) in [
        ("layer ASC", "layer", "asc"),
        ("confidence DESC", "confidence", "desc"),
    ] {
        let select = server
            .mock("POST", "/v1/select")
            .match_body(Matcher::PartialJson(
                serde_json::json!({"order_by": order_by, "order": order, "limit": 7}),
            ))
            .with_status(200)
            .with_body(serde_json::json!({"edges": [], "total": 0}).to_string())
            .create();
        ok_joined(
            &mut session,
            &format!("SELECT * FROM EDGES ORDER BY {clause} LIMIT 7;"),
        );
        select.assert();
    }
    let err = run(&mut session, "SELECT * FROM EDGES ORDER BY target;").unwrap_err();
    assert!(err.contains("ORDER BY target"), "{err}");
}

#[test]
fn insert_sends_its_alpha() {
    let (mut server, mut session) = connect();
    let insert = server
        .mock("POST", "/v1/insert")
        .match_body(Matcher::PartialJson(serde_json::json!({"alpha": 0.5})))
        .with_status(200)
        .with_body(
            serde_json::json!({"inserted": 1, "mode": "constellation", "latency_ms": 1.0})
                .to_string(),
        )
        .create();
    ok_joined(
        &mut session,
        r#"INSERT INTO EDGES (entity, relation, target) VALUES ("a", "b", "c") ALPHA 0.5;"#,
    );
    insert.assert();
}
