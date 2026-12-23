//! A sessioned insert must not hold the session map while it waits for the
//! weights. Inference holds the weights while it waits for the session map, so
//! the other order stops both requests, and every session after them.

mod common;
use common::*;

use std::time::Duration;

use axum::http::StatusCode;

const SESSION_HEADER: &str = "x-session-id";
const SESSION: &str = "inserting-session";
/// Long enough for the insert to reach whichever lock it takes first.
const SETTLE: Duration = Duration::from_millis(200);
const PROGRESS_LIMIT: Duration = Duration::from_secs(5);

fn insert_body(layer: usize) -> serde_json::Value {
    serde_json::json!({"entity": "France", "relation": "capital", "target": "Paris", "layer": layer})
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_sessioned_insert_waits_for_the_weights_without_the_session_map() {
    let (model, _fixture) = model_with_real_weights("m");
    let st = state(vec![model.clone()]);

    // A generation in progress: it owns the weights.
    let (release, released) = std::sync::mpsc::channel::<()>();
    let (held, holding) = tokio::sync::oneshot::channel::<()>();
    let generating = model.clone();
    let generation = std::thread::spawn(move || {
        let _weights = generating.lock_weights_for_gen().expect("weights");
        held.send(()).expect("the test is waiting");
        let _ = released.recv();
    });
    holding.await.expect("the generation holds the weights");

    let app = single_model_router(st.clone());
    let insert = tokio::spawn(post_json_h(
        app,
        "/v1/insert",
        insert_body(0),
        (SESSION_HEADER, SESSION),
    ));
    tokio::time::sleep(SETTLE).await;

    let sweep = tokio::time::timeout(PROGRESS_LIMIT, st.sessions.evict_expired()).await;
    release.send(()).expect("the generation is waiting");
    generation.join().expect("generation thread");
    assert!(
        sweep.is_ok(),
        "the insert held the session map while it waited for the weights"
    );

    let resp = insert.await.expect("insert task");
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(body_json(resp.into_body()).await["inserted"], 1);
}

/// The second insert goes onto the overlay the first one made.
#[tokio::test(flavor = "multi_thread")]
async fn a_second_insert_keeps_the_first() {
    let (model, _fixture) = model_with_real_weights("m");
    let st = state(vec![model]);
    for _ in 0..2 {
        let resp = post_json_h(
            single_model_router(st.clone()),
            "/v1/insert",
            insert_body(0),
            (SESSION_HEADER, SESSION),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(body_json(resp.into_body()).await["mode"], "constellation");
    }
    let sessions = st.sessions.get(SESSION).await;
    assert!(sessions.is_some(), "the session is bound");
}

#[tokio::test]
async fn a_layer_the_model_does_not_have_is_refused() {
    let st = state(vec![model_functional("m")]);
    let resp = post_json(single_model_router(st), "/v1/insert", insert_body(999)).await;
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    let body = body_json(resp.into_body()).await.to_string();
    assert!(body.contains("layer 999 is out of range"), "{body}");
}
