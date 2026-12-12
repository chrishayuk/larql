//! A cached DESCRIBE answer is served only to a request it answers.
//!
//! The key left out `verbose`, kept only the whole part of `min_score`, and
//! said nothing about the overlay the answer was read from, so a request could
//! be served another request's answer, or the model as it was before a patch.
//! And every answer told shared caches to keep it, one session's included.

mod common;
use common::*;

use std::sync::Arc;

use axum::http::StatusCode;
use larql_server::state::AppState;

const CACHE_TTL_SECS: u64 = 60;
/// The entity whose only edge is the feature `inline_delete_patch` deletes.
const ENTITY: &str = "capital";
const DELETED_TARGET: &str = "Europe";
/// The fixture's gate score for that edge is 1.0.
const BELOW_THE_SCORE: f32 = 1.0;
const ABOVE_THE_SCORE: f32 = 1.5;

fn cached() -> Arc<AppState> {
    state_with_cache(vec![model_functional("test")], CACHE_TTL_SECS)
}

async fn edges(st: &Arc<AppState>, min_score: f32, verbose: bool) -> Vec<serde_json::Value> {
    let path =
        format!("/v1/describe?entity={ENTITY}&band=all&min_score={min_score}&verbose={verbose}");
    let resp = get(single_model_router(st.clone()), &path).await;
    assert_eq!(resp.status(), StatusCode::OK);
    let body = body_json(resp.into_body()).await;
    body["edges"].as_array().expect("edges").clone()
}

#[tokio::test]
async fn a_verbose_request_is_not_served_the_plain_answer() {
    let st = cached();
    let plain = edges(&st, BELOW_THE_SCORE, false).await;
    assert_eq!(plain.len(), 1);
    assert!(plain[0].get("count").is_none());
    let verbose = edges(&st, BELOW_THE_SCORE, true).await;
    assert!(verbose[0].get("count").is_some(), "{verbose:?}");
}

#[tokio::test]
async fn a_fractional_min_score_is_part_of_the_request() {
    let st = cached();
    assert_eq!(edges(&st, BELOW_THE_SCORE, false).await.len(), 1);
    assert_eq!(edges(&st, ABOVE_THE_SCORE, false).await.len(), 0);
}

#[tokio::test]
async fn applying_and_removing_a_shared_patch_both_reach_the_next_answer() {
    let st = cached();
    let before = edges(&st, BELOW_THE_SCORE, false).await;
    assert_eq!(before[0]["target"], DELETED_TARGET);

    let resp = post_json(
        single_model_router(st.clone()),
        "/v1/patches/apply",
        inline_delete_patch("delete-europe"),
    )
    .await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(edges(&st, BELOW_THE_SCORE, false).await.len(), 0);

    let resp = delete(single_model_router(st.clone()), "/v1/patches/delete-europe").await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(edges(&st, BELOW_THE_SCORE, false).await, before);
}

#[tokio::test]
async fn a_shared_insert_reaches_the_next_answer() {
    const TARGET: &str = "Germany";
    // Any score: the inserted edge's own score is not what is tested.
    const ANY_SCORE: f32 = -1.0e6;
    let st = cached();
    let before = edges(&st, ANY_SCORE, false).await;
    let resp = post_json(
        single_model_router(st.clone()),
        "/v1/insert",
        serde_json::json!({"entity": ENTITY, "relation": "of", "target": TARGET, "layer": 0}),
    )
    .await;
    assert_eq!(resp.status(), StatusCode::OK);
    let inserted = body_json(resp.into_body()).await;
    assert_eq!(inserted["inserted"], 1, "{inserted}");
    let after = edges(&st, ANY_SCORE, false).await;
    assert!(after.iter().any(|e| e["target"] == TARGET), "{after:?}");
    assert_ne!(after, before);
}

/// An answer read from a session's own overlay belongs to that client. A
/// shared cache must not keep it, and must not answer a session's request with
/// the shared answer. A `304` says the same as the answer it stands for.
#[tokio::test]
async fn a_sessions_answer_is_not_publicly_cacheable() {
    const SESSION_HEADER: &str = "x-session-id";
    const PATCHED: &str = "patched-session";
    const UNPATCHED: &str = "another-session";
    const SHARED: &str = "public, max-age=86400";
    const PRIVATE: &str = "private, no-store";
    let path = format!("/v1/describe?entity={ENTITY}");
    let st = cached();
    let resp = post_json_h(
        single_model_router(st.clone()),
        "/v1/patches/apply",
        inline_delete_patch("delete-europe"),
        (SESSION_HEADER, PATCHED),
    )
    .await;
    assert_eq!(resp.status(), StatusCode::OK);

    let ask = |session: Option<&'static str>, etag: Option<String>| {
        let mut request = axum::http::Request::builder().uri(&path);
        if let Some(id) = session {
            request = request.header(SESSION_HEADER, id);
        }
        if let Some(etag) = etag {
            request = request.header("if-none-match", etag);
        }
        let request = request.body(axum::body::Body::empty()).unwrap();
        tower::ServiceExt::oneshot(single_model_router(st.clone()), request)
    };
    let mut shared_etag = None;
    for (session, expected) in [
        (None, SHARED),
        (Some(UNPATCHED), SHARED),
        (Some(PATCHED), PRIVATE),
    ] {
        let resp = ask(session, None).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(resp.headers()["cache-control"], expected, "{session:?}");
        assert_eq!(resp.headers()["vary"], SESSION_HEADER, "{session:?}");
        let etag = resp.headers()["etag"].to_str().unwrap().to_string();
        shared_etag.get_or_insert(etag);
    }

    let resp = ask(None, shared_etag.clone()).await.unwrap();
    assert_eq!(resp.status(), StatusCode::NOT_MODIFIED);
    assert_eq!(resp.headers()["cache-control"], SHARED);
    assert_eq!(resp.headers()["vary"], SESSION_HEADER);
    // The shared answer's tag does not stand for the session's answer.
    let resp = ask(Some(PATCHED), shared_etag).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(resp.headers()["cache-control"], PRIVATE);
}
