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
    let (model, fixture) = common::model_with_real_weights("synthetic");
    let app = larql_server::routes::single_model_router(common::state(vec![model]));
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
    drop(fixture);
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
