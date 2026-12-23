//! Generation reads the unpatched weights. On a model with edits it says so
//! instead of answering as if they had not been made.

mod common;
use common::*;

use axum::http::StatusCode;

const REFUSAL: &str = "has edits applied";

async fn answer(app: &axum::Router, path: &str, stream: bool) -> (StatusCode, String) {
    let body = serde_json::json!({
        "model": "m", "max_tokens": 1, "stream": stream,
        "prompt": "the capital",
        "messages": [{"role": "user", "content": "the capital"}],
    });
    let resp = post_json(app.clone(), path, body).await;
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    (status, String::from_utf8(bytes.to_vec()).unwrap())
}

#[tokio::test(flavor = "multi_thread")]
async fn a_model_with_edits_refuses_to_generate_without_them() {
    let (model, _fixture) = model_with_q4k_weights("m");
    let app = single_model_router(state(vec![model.clone()]));
    let paths = ["/v1/completions", "/v1/chat/completions"];
    for path in paths {
        let (status, text) = answer(&app, path, false).await;
        assert_eq!(status, StatusCode::OK, "{path}: {text}");
    }

    let meta = make_feature("Paris", 1, 1.0);
    model.patched.write().await.update_feature_meta(0, 0, meta);
    for path in paths {
        let (status, text) = answer(&app, path, false).await;
        assert_eq!(status, StatusCode::CONFLICT, "{path}: {text}");
        assert!(text.contains(REFUSAL), "{path}: {text}");
        // A stream has sent its status by then: the refusal is an event in it.
        let (_, text) = answer(&app, path, true).await;
        assert!(text.contains(REFUSAL), "{path}: {text}");
    }
}
