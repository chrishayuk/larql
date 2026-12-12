//! A session holds one model's edits, and no route changes or shows them as
//! another model's.

mod common;
use common::*;

use std::sync::Arc;
use std::time::Duration;

use axum::http::StatusCode;
use larql_server::session::SessionManager;
use larql_server::state::AppState;

const SESSION_HEADER: &str = "x-session-id";
const SESSION: &str = "bound-session";
const PATCH: &str = "delete-europe";

/// Two models served side by side, and a session that patched model `a`.
async fn patched_on_a() -> Arc<AppState> {
    let st = state(vec![model_functional("a"), model_functional("b")]);
    let resp = post_json_h(
        multi_model_router(st.clone()),
        "/v1/a/patches/apply",
        inline_delete_patch(PATCH),
        (SESSION_HEADER, SESSION),
    )
    .await;
    assert_eq!(resp.status(), StatusCode::OK);
    st
}

async fn patches_on(st: &Arc<AppState>, model: &str) -> usize {
    let path = format!("/v1/{model}/patches");
    let resp = get_h(
        multi_model_router(st.clone()),
        &path,
        (SESSION_HEADER, SESSION),
    )
    .await;
    assert_eq!(resp.status(), StatusCode::OK);
    let body = body_json(resp.into_body()).await;
    body["patches"].as_array().expect("patches").len()
}

/// Refused whether or not the session has an overlay yet: applied to the
/// overlay it would edit the wrong model, and installed beside it no read
/// would ever see it.
#[tokio::test]
async fn a_patch_for_another_model_is_refused() {
    let bound = state(vec![model_functional("a"), model_functional("b")]);
    bound.sessions.bind(SESSION, "a").await;
    for st in [bound, patched_on_a().await] {
        let before = patches_on(&st, "a").await;
        let resp = post_json_h(
            multi_model_router(st.clone()),
            "/v1/b/patches/apply",
            inline_delete_patch("for-b"),
            (SESSION_HEADER, SESSION),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let body = body_json(resp.into_body()).await.to_string();
        assert!(body.contains("bound to model 'a'"), "{body}");
        assert_eq!(patches_on(&st, "a").await, before);
    }
}

#[tokio::test]
async fn an_insert_for_another_model_leaves_the_session_as_it_was() {
    let st = patched_on_a().await;
    let resp = post_json_h(
        multi_model_router(st.clone()),
        "/v1/b/insert",
        serde_json::json!({"entity": "France", "relation": "of", "target": "Germany", "layer": 0}),
        (SESSION_HEADER, SESSION),
    )
    .await;
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    let body = body_json(resp.into_body()).await.to_string();
    assert!(body.contains("bound to model 'a'"), "{body}");

    // The session still sees model `a` with one deletion and no insert.
    let resp = post_json_h(
        multi_model_router(st.clone()),
        "/v1/a/select",
        serde_json::json!({}),
        (SESSION_HEADER, SESSION),
    )
    .await;
    assert_eq!(body_json(resp.into_body()).await["total"], 2);
}

#[tokio::test]
async fn another_models_route_neither_lists_nor_removes_the_patch() {
    let st = patched_on_a().await;
    assert_eq!(patches_on(&st, "a").await, 1);
    assert_eq!(patches_on(&st, "b").await, 0);
    for (model, expected) in [("b", StatusCode::NOT_FOUND), ("a", StatusCode::OK)] {
        let request = axum::http::Request::builder()
            .method("DELETE")
            .uri(format!("/v1/{model}/patches/{PATCH}"))
            .header(SESSION_HEADER, SESSION)
            .body(axum::body::Body::empty())
            .unwrap();
        let resp = tower::ServiceExt::oneshot(multi_model_router(st.clone()), request)
            .await
            .unwrap();
        assert_eq!(resp.status(), expected, "model {model}");
    }
    assert_eq!(patches_on(&st, "a").await, 0);
}

/// Past its idle limit a session reads as the shared model, so a patch that
/// arrives then starts a new session. It must not revive the edits the client
/// can no longer see.
#[tokio::test]
async fn a_patch_after_expiry_starts_from_the_model() {
    const IDLE_LIMIT_SECS: u64 = 1;
    let sessions = SessionManager::new(IDLE_LIMIT_SECS);
    let model = model_functional("a");
    let patch = |name: &str| -> larql_vindex::VindexPatch {
        serde_json::from_value(inline_delete_patch(name)["patch"].clone()).expect("patch")
    };
    sessions
        .apply_patch(SESSION, &model, patch("old"))
        .await
        .expect("first patch");
    let lease = sessions.bind(SESSION, "a").await;
    // The session clock counts from when it was made, so idle time has to pass.
    tokio::time::sleep(sessions.ttl() + Duration::from_millis(100)).await;

    let (_, active) = sessions
        .apply_patch(SESSION, &model, patch("new"))
        .await
        .expect("patch after expiry");
    assert_eq!(active, 1, "the expired session's patch came back");
    assert!(!lease.is_alive(), "the expired session's lease is retired");
}
