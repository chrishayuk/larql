//! `/v1/stream` INFER over a real WebSocket.
//!
//! The default mode used to take the overlay lock with a blocking call on the
//! async thread, which Tokio answers with a panic: the socket closed and no
//! prediction arrived.

mod common;

use std::net::SocketAddr;

use tungstenite::{connect, Message};

/// Serve the synthetic model and return what one command answers, up to and
/// including `last`.
async fn answers(command: serde_json::Value, last: &'static str) -> Vec<serde_json::Value> {
    let (model, _fixture) = common::model_with_real_weights("synthetic");
    answers_from(vec![model], command, last).await
}

/// As the server is wired: with the work limit the socket's commands draw on.
async fn answers_from(
    models: Vec<std::sync::Arc<larql_server::state::LoadedModel>>,
    command: serde_json::Value,
    last: &'static str,
) -> Vec<serde_json::Value> {
    let limit = larql_server::work::WorkLimit::new(1);
    let app = larql_server::routes::single_model_router(common::state(models)).layer(
        axum::middleware::from_fn_with_state(limit, larql_server::work::limit_middleware),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address: SocketAddr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let received = tokio::task::spawn_blocking(move || {
        let (mut socket, _) = connect(format!("ws://{address}/v1/stream")).unwrap();
        socket
            .send(Message::Text(command.to_string().into()))
            .unwrap();
        let mut received = Vec::new();
        while let Ok(message) = socket.read() {
            let Message::Text(text) = message else {
                continue;
            };
            let value: serde_json::Value = serde_json::from_str(&text).unwrap();
            let done = value["type"] == last || value["type"] == "error";
            received.push(value);
            if done {
                break;
            }
        }
        received
    })
    .await
    .unwrap();
    server.abort();
    received
}

#[tokio::test(flavor = "multi_thread")]
async fn infer_answers_in_every_mode() {
    const TOP: usize = 3;
    for mode in [None, Some("walk"), Some("dense")] {
        let mut command = serde_json::json!({
            "type": "infer", "prompt": "the capital of France is", "top": TOP,
        });
        if let Some(mode) = mode {
            command["mode"] = mode.into();
        }
        let received = answers(command, "infer_done").await;
        let kinds: Vec<_> = received.iter().map(|m| m["type"].clone()).collect();
        assert_eq!(kinds.len(), TOP + 1, "mode {mode:?}: {kinds:?}");
        assert!(kinds[..TOP].iter().all(|kind| kind == "prediction"));
        assert_eq!(kinds[TOP], "infer_done", "mode {mode:?}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn describe_ends_with_done() {
    let command = serde_json::json!({"type": "describe", "entity": "France"});
    let received = answers(command, "done").await;
    assert_eq!(received.last().unwrap()["type"], "done");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_command_the_server_cannot_serve_as_asked_is_an_error() {
    let over_rows = larql_server::routes::limits::MAX_RESULT_ROWS + 1;
    let over_tokens = larql_server::routes::limits::MAX_GENERATION_TOKENS + 1;
    for (command, named) in [
        (serde_json::json!({"type": "sing"}), "sing"),
        (
            serde_json::json!({"type": "infer", "prompt": "the", "top": over_rows}),
            "top",
        ),
        (
            serde_json::json!({"type": "infer", "prompt": "the", "mode": "warp"}),
            "warp",
        ),
        (
            serde_json::json!({"type": "generate", "prompt": "the", "max_tokens": over_tokens}),
            "max_tokens",
        ),
    ] {
        let received = answers(command, "error").await;
        assert_eq!(received.len(), 1, "{received:?}");
        let message = received[0]["message"].as_str().unwrap();
        assert!(message.contains(named), "{message}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn generate_answers_and_refuses_a_model_with_edits() {
    let (model, _fixture) = common::model_with_q4k_weights("synthetic");
    let command = serde_json::json!({"type": "generate", "prompt": "the", "max_tokens": 1});
    let received = answers_from(vec![model.clone()], command.clone(), "done").await;
    assert_eq!(received.last().unwrap()["type"], "done", "{received:?}");

    let meta = common::make_feature("Paris", 1, 1.0);
    model.patched.write().await.update_feature_meta(0, 0, meta);
    let received = answers_from(vec![model], command, "done").await;
    let last = received.last().unwrap();
    assert_eq!(last["type"], "error", "{received:?}");
    assert!(last["message"].as_str().unwrap().contains("edits"));
}
