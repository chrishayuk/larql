//! WS /v1/stream — WebSocket streaming for layer-by-layer DESCRIBE.
//!
//! Client sends JSON messages, server streams results back layer by layer.
//!
//! Protocol:
//!   → {"type": "describe", "entity": "France"}
//!   ← {"type": "layer", "layer": 14, "edges": [...]}
//!   ← {"type": "layer", "layer": 15, "edges": [...]}
//!   ← {"type": "done", "total_edges": 6, "latency_ms": 12.3}

use std::sync::Arc;

use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::State;
use axum::response::Response;
use axum::Extension;

use crate::band_utils::{
    filter_layers_by_band, get_layer_bands, INFER_MODE_DENSE, INFER_MODE_WALK,
    PROBE_RELATION_SOURCE,
};
use crate::routes::limits;
use crate::state::{elapsed_ms, AppState};
use crate::work::WorkLimit;

// WebSocket message type strings (outbound protocol contract).
const WS_TYPE_ERROR: &str = "error";
const WS_TYPE_LAYER: &str = "layer";
const WS_TYPE_DONE: &str = "done";
const WS_TYPE_PREDICTION: &str = "prediction";
const WS_TYPE_INFER_DONE: &str = "infer_done";

// Inbound message type strings.
const WS_CMD_DESCRIBE: &str = "describe";
const WS_CMD_INFER: &str = "infer";
const WS_CMD_GENERATE: &str = "generate";
const WS_CMD_CANCEL: &str = "cancel";
const WS_TYPE_TOKEN: &str = "token";

/// Predictions a WebSocket `infer` command gets when it omits `top`.
const DEFAULT_INFER_ROWS: usize = 5;

/// Default `max_tokens` for a WebSocket `generate` command that omits it.
const DEFAULT_STREAM_MAX_TOKENS: usize = 256;

fn ws_error(message: impl Into<String>) -> serde_json::Value {
    serde_json::json!({"type": WS_TYPE_ERROR, "message": message.into()})
}

/// Send a JSON value over the WebSocket as a text frame. Returns the
/// underlying `axum::Error` if the peer has disconnected; callers
/// typically use [`send_msg_or_return`] to short-circuit cleanly.
async fn send_msg(socket: &mut WebSocket, value: &serde_json::Value) -> Result<(), axum::Error> {
    socket.send(Message::Text(value.to_string().into())).await
}

/// Convenience: send + return on send failure (peer disconnected).
/// Centralises the disconnect-handling pattern that otherwise repeats
/// at every send site. Used inside loops where one bad write means
/// the whole stream is over.
async fn send_msg_or_return(socket: &mut WebSocket, value: &serde_json::Value) -> bool {
    send_msg(socket, value).await.is_ok()
}

/// Send an error message, ignoring failures. The error is the last
/// thing we'd send before returning anyway, so a closed socket here
/// is fine.
async fn send_error(socket: &mut WebSocket, message: impl Into<String>) {
    let _ = send_msg(socket, &ws_error(message)).await;
}

fn ws_layer(layer: usize, edges: Vec<serde_json::Value>) -> serde_json::Value {
    serde_json::json!({
        "type": WS_TYPE_LAYER,
        "layer": layer,
        "edges": edges,
    })
}

fn ws_done(entity: impl Into<String>, total_edges: usize, latency_ms: f64) -> serde_json::Value {
    serde_json::json!({
        "type": WS_TYPE_DONE,
        "entity": entity.into(),
        "total_edges": total_edges,
        "latency_ms": latency_ms,
    })
}

fn ws_empty_done() -> serde_json::Value {
    serde_json::json!({"type": WS_TYPE_DONE, "total_edges": 0, "latency_ms": 0})
}

fn ws_prediction(rank: usize, token: &str, prob: f64) -> serde_json::Value {
    serde_json::json!({
        "type": WS_TYPE_PREDICTION,
        "rank": rank,
        "token": token,
        "probability": (prob * 10000.0).round() / 10000.0,
    })
}

fn ws_infer_done(
    prompt: impl Into<String>,
    mode: impl Into<String>,
    predictions: usize,
    latency_ms: f64,
) -> serde_json::Value {
    serde_json::json!({
        "type": WS_TYPE_INFER_DONE,
        "prompt": prompt.into(),
        "mode": mode.into(),
        "predictions": predictions,
        "latency_ms": latency_ms,
    })
}

/// The reply to `cancel`. A running V2 generation has no way to be told to
/// stop: its tokens are discarded, but it computes to its end. The reply says
/// so rather than claim the work is over.
fn ws_cancelled(tokens: usize, compute_stopped: bool, latency_ms: f64) -> serde_json::Value {
    serde_json::json!({
        "type": WS_TYPE_DONE,
        "tokens": tokens,
        "cancelled": true,
        "compute_stopped": compute_stopped,
        "latency_ms": latency_ms,
    })
}

/// `top` of an infer command. It sizes an allocation, so it is bounded.
fn requested_rows(request: &serde_json::Value) -> Result<usize, String> {
    let top = request["top"].as_u64().map_or(DEFAULT_INFER_ROWS, |n| {
        usize::try_from(n).unwrap_or(usize::MAX)
    });
    limits::within("top", top, limits::MAX_RESULT_ROWS)
}

#[utoipa::path(
    get,
    path = "/v1/stream",
    tag = "admin",
    responses(
        (status = 101, description = "\
WebSocket upgrade. After upgrade:\n\n\
**Client → server** (text frames, JSON):\n\
- `{\"type\":\"describe\", \"entity\":\"France\", \"band\":\"all\"}` — streams layer-by-layer describe.\n\
- `{\"type\":\"infer\", \"prompt\":\"The capital of France is\", \"top\":5, \"mode\":\"walk\"}` — \
streams top-K predictions one at a time.\n\n\
**Server → client** (text frames, JSON):\n\
- `{\"type\":\"layer\", \"layer\":N, \"edges\":[...]}` — per-layer describe output.\n\
- `{\"type\":\"done\", \"entity\":..., \"total_edges\":N, \"latency_ms\":M}` — describe finished.\n\
- `{\"type\":\"prediction\", \"rank\":I, \"token\":..., \"probability\":P}` — inference result.\n\
- `{\"type\":\"infer_done\", \"prompt\":..., \"mode\":..., \"predictions\":N, \"latency_ms\":M}` — inference finished.\n\
- `{\"type\":\"error\", \"message\":...}` — protocol or runtime error.\n"),
    ),
)]
pub async fn handle_stream(
    State(state): State<Arc<AppState>>,
    limit: Option<Extension<WorkLimit>>,
    ws: WebSocketUpgrade,
) -> Response {
    let limit = limit.map(|Extension(limit)| limit);
    ws.on_upgrade(move |socket| handle_socket(socket, state, limit))
}

/// The upgrade request is over by the time this runs, so each command takes
/// its own permit from `limit`; an idle connection holds none.
async fn handle_socket(mut socket: WebSocket, state: Arc<AppState>, limit: Option<WorkLimit>) {
    while let Some(Ok(msg)) = socket.recv().await {
        let text = match msg {
            Message::Text(t) => t,
            Message::Close(_) => break,
            _ => continue,
        };

        let request: serde_json::Value = match serde_json::from_str(&text) {
            Ok(v) => v,
            Err(e) => {
                send_error(&mut socket, e.to_string()).await;
                continue;
            }
        };

        let command = handle_command(&mut socket, &state, &request);
        match &limit {
            Some(limit) => limit.run(command).await,
            None => command.await,
        }
    }
}

async fn handle_command(
    socket: &mut WebSocket,
    state: &Arc<AppState>,
    request: &serde_json::Value,
) {
    let msg_type = request["type"].as_str().unwrap_or("");
    match msg_type {
        WS_CMD_DESCRIBE => {
            handle_stream_describe(socket, state, request).await;
        }
        WS_CMD_INFER => {
            handle_stream_infer(socket, state, request).await;
        }
        WS_CMD_GENERATE => {
            handle_stream_generate(socket, state, request).await;
        }
        WS_CMD_CANCEL => {
            // cancel is handled inside handle_stream_generate via the socket
            // receiving a cancel frame while generation is running. A
            // top-level cancel (no active generation) is a no-op.
        }
        _ => {
            send_error(
                socket,
                format!("unknown message type: {msg_type}. Supported: describe, infer, generate"),
            )
            .await;
        }
    }
}

async fn handle_stream_describe(
    socket: &mut WebSocket,
    state: &Arc<AppState>,
    request: &serde_json::Value,
) {
    for msg in stream_describe_messages(state, request).await {
        if !send_msg_or_return(socket, &msg).await {
            return;
        }
    }
}

async fn stream_describe_messages(
    state: &AppState,
    request: &serde_json::Value,
) -> Vec<serde_json::Value> {
    let entity = match request["entity"].as_str() {
        Some(e) => e.to_string(),
        None => return vec![ws_error("missing entity")],
    };

    let model = match state.v2_or_unsupported(None) {
        Ok(m) => m,
        Err(e) => return vec![ws_error(e.message())],
    };

    let band = request["band"].as_str().unwrap_or("all");

    // Run the describe in a blocking task and stream results layer by layer.
    let start = std::time::Instant::now();

    let encoding = match model.tokenizer.encode(entity.as_str(), false) {
        Ok(e) => e,
        Err(e) => return vec![ws_error(e.to_string())],
    };
    let token_ids: Vec<u32> = encoding.get_ids().to_vec();
    if token_ids.is_empty() {
        return vec![ws_empty_done()];
    }

    let hidden = model.embeddings.shape()[1];
    let query = if token_ids.len() == 1 {
        model
            .embeddings
            .row(token_ids[0] as usize)
            .mapv(|v| v * model.embed_scale)
    } else {
        let mut avg = larql_vindex::ndarray::Array1::<f32>::zeros(hidden);
        for &tok in &token_ids {
            avg += &model
                .embeddings
                .row(tok as usize)
                .mapv(|v| v * model.embed_scale);
        }
        avg /= token_ids.len() as f32;
        avg
    };

    let bands = get_layer_bands(&model);

    let patched = model.patched.read().await;
    let all_layers = patched.loaded_layers();

    let scan_layers = filter_layers_by_band(all_layers, band, &bands);

    let entity_lower = entity.to_lowercase();
    let mut total_edges = 0;
    let mut messages = Vec::new();

    // Stream layer by layer.
    for &layer in &scan_layers {
        let hits = patched.gate_knn(layer, &query, 20);
        let mut edges = Vec::new();

        for (feature, gate_score) in &hits {
            if *gate_score < 5.0 {
                continue;
            }
            if let Some(meta) = patched.feature_meta(layer, *feature) {
                let tok = meta.top_token.trim();
                if tok.is_empty() || tok.len() < 2 || tok.to_lowercase() == entity_lower {
                    continue;
                }
                let mut edge = serde_json::json!({
                    "target": tok,
                    "gate_score": (*gate_score * 10.0).round() / 10.0,
                    "feature": feature,
                });
                if let Some(label) = model.probe_labels.get(&(layer, *feature)) {
                    edge["relation"] = serde_json::json!(label);
                    edge["source"] = serde_json::json!(PROBE_RELATION_SOURCE);
                }
                edges.push(edge);
            }
        }

        total_edges += edges.len();

        messages.push(ws_layer(layer, edges));
    }

    messages.push(ws_done(entity, total_edges, elapsed_ms(start)));
    messages
}

/// Handle streaming INFER: run forward pass and stream top-K predictions.
///
/// Protocol:
///   → {"type": "infer", "prompt": "The capital of France is", "top": 5, "mode": "walk"}
///   ← {"type": "prediction", "rank": 1, "token": "Paris", "probability": 0.9791}
///   ← {"type": "prediction", "rank": 2, "token": "the", "probability": 0.0042}
///   ← {"type": "infer_done", "prompt": "...", "mode": "walk", "latency_ms": 210}
async fn handle_stream_infer(
    socket: &mut WebSocket,
    state: &Arc<AppState>,
    request: &serde_json::Value,
) {
    let prompt = match request["prompt"].as_str() {
        Some(p) if !p.is_empty() => p.to_string(),
        _ => {
            send_error(socket, "missing or empty prompt").await;
            return;
        }
    };

    let model = match state.v2_or_unsupported(None) {
        Ok(m) => m,
        Err(e) => {
            send_error(socket, e.message()).await;
            return;
        }
    };

    if model.infer_disabled {
        send_error(socket, "inference disabled (--no-infer)").await;
        return;
    }

    // Validate access first; hold the guard only inside the sync
    // prediction block below so it doesn't cross any await
    // (`std::sync::RwLockReadGuard` is `!Send`). Map straight to a
    // String so the Result doesn't keep the guard alive past `?`.
    let weights_check: Result<(), String> = model.get_or_load_weights().map(|_| ());
    if let Err(e) = weights_check {
        send_error(socket, e).await;
        return;
    }

    let top_k = match requested_rows(request) {
        Ok(n) => n,
        Err(e) => {
            send_error(socket, e).await;
            return;
        }
    };
    let mode = request["mode"].as_str().unwrap_or(INFER_MODE_WALK);
    if mode != INFER_MODE_WALK && mode != INFER_MODE_DENSE {
        send_error(
            socket,
            format!("unknown mode '{mode}' (expected '{INFER_MODE_WALK}' or '{INFER_MODE_DENSE}')"),
        )
        .await;
        return;
    }

    let encoding = match model.tokenizer.encode(prompt.as_str(), true) {
        Ok(e) => e,
        Err(e) => {
            send_error(socket, e.to_string()).await;
            return;
        }
    };
    let token_ids: Vec<u32> = encoding.get_ids().to_vec();
    if token_ids.is_empty() {
        send_error(socket, "empty prompt after tokenization").await;
        return;
    }

    let start = std::time::Instant::now();

    // The forward pass is synchronous and takes blocking locks, neither of
    // which belongs on an async thread: `blocking_read` panics on one.
    let dense = mode == INFER_MODE_DENSE;
    let computing = Arc::clone(&model);
    let computed = crate::work::spawn_blocking(move || {
        let weights = computing.get_or_load_weights()?;
        if dense {
            let out = larql_inference::predict(&weights, &computing.tokenizer, &token_ids, top_k);
            return Ok(out.predictions);
        }
        let patched = computing.patched.blocking_read();
        let out = larql_inference::infer_patched(
            &weights,
            &computing.tokenizer,
            &*patched,
            Some(&patched.knn_store),
            &token_ids,
            top_k,
            &larql_inference::KnnRouteMode::from_env(),
        );
        Ok::<_, String>(out.predictions)
    })
    .await;
    let predictions = match computed {
        Ok(Ok(predictions)) => predictions,
        Ok(Err(e)) => {
            send_error(socket, e).await;
            return;
        }
        Err(e) => {
            send_error(socket, format!("inference failed: {e}")).await;
            return;
        }
    };

    // Stream each prediction.
    for (rank, (token, prob)) in predictions.iter().enumerate() {
        let msg = ws_prediction(rank + 1, token, *prob);
        if !send_msg_or_return(socket, &msg).await {
            return;
        }
    }

    let done_msg = ws_infer_done(prompt, mode, predictions.len(), elapsed_ms(start));
    let _ = send_msg(socket, &done_msg).await;
}

/// WebSocket streaming token generation.
///
/// Protocol:
///   → {"type": "generate", "prompt": "...", "max_tokens": 200}
///   ← {"type": "token", "text": "Paris", "index": 0}
///   ← {"type": "token", "text": ",", "index": 1}
///   ...
///   ← {"type": "done", "tokens": N, "latency_ms": 210.5}
///
/// Client can abort early by sending:
///   → {"type": "cancel"}
///   ← {"type": "done", "tokens": N, "cancelled": true, "compute_stopped": false}
/// `compute_stopped` is false while the engine is still working through the
/// abandoned generation; no more of it is sent.
///
/// Uses `generate_streaming` — the same engine as SSE /v1/chat/completions.
/// Requires inference-level weights (same constraints as `infer`).
async fn handle_stream_generate(
    socket: &mut WebSocket,
    state: &Arc<AppState>,
    request: &serde_json::Value,
) {
    let prompt = match request["prompt"].as_str() {
        Some(p) if !p.is_empty() => p.to_string(),
        _ => {
            send_error(socket, "missing or empty prompt").await;
            return;
        }
    };
    let requested = request["max_tokens"]
        .as_u64()
        .map(|v| usize::try_from(v).unwrap_or(usize::MAX));
    let max_tokens =
        match limits::generation_tokens("max_tokens", requested, DEFAULT_STREAM_MAX_TOKENS) {
            Ok(n) => n,
            Err(e) => {
                send_error(socket, e).await;
                return;
            }
        };

    let model = match state.v2_or_unsupported(None) {
        Ok(m) => m,
        Err(e) => {
            send_error(socket, e.message()).await;
            return;
        }
    };
    if model.infer_disabled {
        send_error(socket, "inference disabled (--no-infer)").await;
        return;
    }
    if model.get_or_load_weights().is_err() {
        send_error(socket, "weights unavailable — server may be starting up").await;
        return;
    }

    let encoding = match model.tokenizer.encode(prompt.as_str(), true) {
        Ok(e) => e,
        Err(e) => {
            send_error(socket, e.to_string()).await;
            return;
        }
    };
    let token_ids: Vec<u32> = encoding.get_ids().to_vec();
    if token_ids.is_empty() {
        send_error(socket, "empty prompt after tokenization").await;
        return;
    }

    // Run generation on a blocking thread; stream tokens back via channel.
    let (tx, mut rx) = tokio::sync::mpsc::channel::<String>(64);
    let start = std::time::Instant::now();

    let gen_handle = crate::work::spawn_blocking(move || {
        let mut weights_guard = match model.lock_weights_for_gen() {
            Ok(w) => w,
            Err(e) => {
                let _ = tx.blocking_send(
                    serde_json::json!({"type": WS_TYPE_ERROR, "message": e}).to_string(),
                );
                return;
            }
        };
        // The client may have gone while this waited for the weights.
        if tx.is_closed() {
            return;
        }
        let weights: &mut larql_inference::ModelWeights = &mut weights_guard;
        let patched = model.patched.blocking_read();
        let index = match crate::state::base_only(&patched, "WebSocket generate") {
            Ok(index) => index,
            Err(e) => {
                let _ = tx.blocking_send(ws_error(e.message()).to_string());
                return;
            }
        };
        let backend = larql_compute::default_backend();
        let cached_layers = larql_inference::CachedLayerGraph::from_residuals(Vec::new());
        let num_layers = weights.num_layers;
        let eos = larql_inference::layer_graph::EosConfig::builtin();
        let sampling = larql_inference::layer_graph::SamplingConfig::greedy();

        let mut idx: usize = 0;
        let on_token = move |_id: u32, text: &str, _prob: f64| {
            let msg =
                serde_json::json!({"type": WS_TYPE_TOKEN, "text": text, "index": idx}).to_string();
            idx += 1;
            let _ = tx.blocking_send(msg);
        };

        larql_inference::layer_graph::generate_streaming(
            weights,
            &model.tokenizer,
            &token_ids,
            max_tokens,
            index,
            &*backend,
            &cached_layers,
            0..num_layers,
            sampling,
            &eos,
            on_token,
            None,
        );
    });

    // Forward tokens to the WebSocket; watch for a cancel frame from client.
    let mut token_count: usize = 0;
    loop {
        tokio::select! {
            // Token from generation thread.
            msg = rx.recv() => {
                match msg {
                    None => break, // generation finished
                    Some(json_str) => {
                        if json_str.contains(WS_TYPE_TOKEN) { token_count += 1; }
                        if socket.send(Message::Text(json_str.into())).await.is_err() {
                            gen_handle.abort();
                            return;
                        }
                    }
                }
            }
            // Client message (cancel or close).
            client_msg = socket.recv() => {
                match client_msg {
                    Some(Ok(Message::Text(t))) => {
                        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&t) {
                            if v["type"].as_str() == Some(WS_CMD_CANCEL) {
                                // Only a generation that has not started yet
                                // can still be called off here.
                                gen_handle.abort();
                                let _ = send_msg(socket, &ws_cancelled(
                                    token_count,
                                    gen_handle.is_finished(),
                                    elapsed_ms(start),
                                )).await;
                                return;
                            }
                        }
                    }
                    Some(Ok(Message::Close(_))) | None => {
                        gen_handle.abort();
                        return;
                    }
                    _ => {}
                }
            }
        }
    }

    let latency = elapsed_ms(start);
    let _ = send_msg(
        socket,
        &serde_json::json!({
            "type": WS_TYPE_DONE,
            "tokens": token_count,
            "latency_ms": latency,
        }),
    )
    .await;
}

#[cfg(test)]
mod tests;
