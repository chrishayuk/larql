//! Sizes a client chooses are refused at the route, before any work that
//! grows with them.

mod common;
use common::*;

use axum::http::StatusCode;
use larql_inference::ffn::moe_remote::{
    encode_layer_batch_request, encode_layer_batch_request_f16, LAYER_BATCH_CONTENT_TYPE,
    LAYER_BATCH_F16_CONTENT_TYPE,
};
use larql_server::routes::limits::{
    MAX_EMBEDDING_INPUTS, MAX_EMBED_TOKENS, MAX_GENERATION_TOKENS, MAX_RESULT_ROWS,
};

async fn refusal(path: &str, body: serde_json::Value) -> String {
    let (model, _fixture) = model_with_real_weights("m");
    let resp = post_json(single_model_router(state(vec![model])), path, body).await;
    let status = resp.status();
    let text = body_json(resp.into_body()).await.to_string();
    assert_eq!(status, StatusCode::BAD_REQUEST, "{path}: {text}");
    text
}

#[tokio::test]
async fn a_result_count_past_the_bound_is_refused() {
    let over = MAX_RESULT_ROWS + 1;
    for (path, field) in [
        ("/v1/infer", "top"),
        ("/v1/explain-infer", "top"),
        ("/v1/explain-infer", "per_layer"),
    ] {
        let mut body = serde_json::json!({"prompt": "the capital"});
        body[field] = over.into();
        assert!(refusal(path, body).await.contains(field));
    }
}

#[tokio::test]
async fn an_unknown_infer_mode_is_refused() {
    let body = serde_json::json!({"prompt": "the capital", "mode": "warp"});
    assert!(refusal("/v1/infer", body).await.contains("warp"));
}

#[tokio::test]
async fn an_oversized_embedding_request_is_refused() {
    let tokens = vec![1u32; MAX_EMBED_TOKENS + 1];
    refusal("/v1/embed", serde_json::json!({"token_ids": tokens})).await;
    refusal("/v1/embeddings", serde_json::json!({"input": tokens})).await;
    let texts = vec!["a"; MAX_EMBEDDING_INPUTS + 1];
    refusal("/v1/embeddings", serde_json::json!({"input": texts})).await;
    let token_lists = vec![[1u32]; MAX_EMBEDDING_INPUTS + 1];
    refusal("/v1/embeddings", serde_json::json!({"input": token_lists})).await;
}

#[tokio::test]
async fn a_logits_row_count_past_the_bound_is_refused() {
    let body = serde_json::json!({"residual": [0.0], "top_k": MAX_RESULT_ROWS + 1});
    assert!(refusal("/v1/logits", body).await.contains("top_k"));
}

/// The K/V tables are sized from the token budget.
#[tokio::test]
async fn a_generation_budget_past_the_bound_is_refused() {
    let body = serde_json::json!({
        "model": "m", "prompt": "the capital", "max_tokens": MAX_GENERATION_TOKENS + 1,
    });
    assert!(refusal("/v1/completions", body)
        .await
        .contains("max_tokens"));
}

#[tokio::test]
async fn a_layer_batch_residual_of_another_width_is_refused() {
    use axum::body::Body;
    use tower::ServiceExt;
    let (model, _fixture) = model_with_real_weights("m");
    let hidden = model.config.hidden_size;
    let app = single_model_router(state(vec![model]));
    let encodings = [
        (
            LAYER_BATCH_CONTENT_TYPE,
            "/v1/experts/layer-batch",
            encode_layer_batch_request as fn(usize, &[f32], &[u32], &[f32]) -> Vec<u8>,
        ),
        (
            LAYER_BATCH_F16_CONTENT_TYPE,
            "/v1/experts/layer-batch-f16",
            encode_layer_batch_request_f16,
        ),
    ];
    for (content_type, path, encode) in encodings {
        for width in [hidden - 1, hidden + 1] {
            let request = axum::http::Request::post(path)
                .header("content-type", content_type)
                .body(Body::from(encode(0, &vec![0.5; width], &[0], &[1.0])))
                .unwrap();
            let resp = app.clone().oneshot(request).await.unwrap();
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
            let text = body_json(resp.into_body()).await.to_string();
            assert!(text.contains("hidden_size"), "{text}");
        }
    }
}
