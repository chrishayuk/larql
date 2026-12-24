//! ADR-0018 MoE dispatch: per-expert shard resolution, H3 and raw proxying.

use crate::dispatch::{hedged_post_json, merge_shard_responses, ShardReply};
#[cfg(feature = "http3")]
use crate::dispatch::{HedgeOutcome, ShardError};
use axum::body::Bytes;
use axum::http::{header, StatusCode};
use axum::response::Response;
use larql_router_protocol::walk_ffn as walk_ffn_wire;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Arc;

#[allow(unused_imports)]
use super::*;

/// ADR-0018 — MoE dispatch path. For each `(layer, [experts])` entry:
///
///   1. Resolve every `(layer, expert)` pair to its owning shard via
///      `GridState::route_all_experts`. Grid-only — MoE has no static
///      shard fallback.
///   2. Group the pairs by destination URL so each shard gets one
///      sub-request carrying every `(layer, expert)` it owns from this
///      call.
///   3. Build a JSON body per shard: the caller's own body (residual,
///      `seq_len`, `full_output`, …) with the expert selection narrowed
///      to `layer_experts` for that shard.
///   4. Fan out in parallel; merge responses with the existing
///      [`merge_shard_responses`] envelope.
///
/// Routing requires a live grid — MoE deployments never use static
/// `--shards`. If `state.grid` is `None` the handler 503s with a
/// helpful message.
pub(super) async fn handle_moe_dispatch(
    state: Arc<AppState>,
    model_id: Option<&str>,
    pairs: &[(usize, Vec<u32>)],
    request: &Value,
) -> Result<Response, (StatusCode, String)> {
    let Some(grid) = &state.grid else {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            "MoE routing requires a self-assembling grid (--grid-port); \
             this router was started in static --shards-only mode"
                .to_string(),
        ));
    };

    // Flatten the (layer, [experts]) list into individual (layer, expert)
    // pairs that route_all_experts can resolve.
    let flat: Vec<(usize, u32)> = pairs
        .iter()
        .flat_map(|(layer, experts)| experts.iter().map(move |&e| (*layer, e)))
        .collect();

    let layer_expert_urls = {
        let guard = grid.read();
        guard
            .route_all_experts(model_id, &flat)
            .map_err(|(layer, expert)| {
                (
                    StatusCode::SERVICE_UNAVAILABLE,
                    format!("no shard owns (layer {layer}, expert {expert}) in this router"),
                )
            })?
    };

    // Group (layer, expert) pairs by destination URL → per-shard
    // sub-request payload.
    let mut by_url: HashMap<String, HashMap<usize, Vec<u32>>> = HashMap::new();
    for ((layer, expert), url) in &layer_expert_urls {
        by_url
            .entry(url.clone())
            .or_default()
            .entry(*layer)
            .or_default()
            .push(*expert);
    }

    // ADR-0021 — derive a secondary URL per primary group when hedging
    // is enabled. Hedge only fires on the reqwest path; the h3 fan-out
    // already gets per-stream independence (ADR-0019), and a hedged h3
    // helper isn't in scope for this ADR.
    let hedge_after = state.hedge_after;
    let secondary_by_primary: HashMap<String, Option<String>> = if hedge_after.is_some() {
        let mut out = HashMap::with_capacity(by_url.len());
        let guard = grid.read();
        for (primary, layer_to_experts) in &by_url {
            let units: Vec<_> = layer_to_experts
                .iter()
                .flat_map(|(l, experts)| experts.iter().map(move |e| (*l as u32, Some(*e))))
                .collect();
            out.insert(
                primary.clone(),
                guard.hedge_target(model_id, &units, primary),
            );
        }
        out
    } else {
        HashMap::new()
    };

    let mut handles = Vec::new();
    for (url, layer_to_experts) in by_url {
        let layers: Vec<usize> = layer_to_experts.keys().copied().collect();
        let sub_body = expert_subrequest_body(request, layer_to_experts);

        // ADR-0019 — when the operator opted into `--http3-shards`,
        // dispatch the MoE sub-request through h3 instead of
        // reqwest. h3 gives per-stream independence over QUIC, which
        // is the whole point: parallel per-token expert sub-requests
        // to the same shard stop blocking each other on TCP HoL.
        #[cfg(feature = "http3")]
        if let Some(h3) = state.h3_client.clone() {
            let target = url.clone();
            let h3_handle: tokio::task::JoinHandle<(Result<Value, ShardError>, HedgeOutcome)> =
                tokio::spawn(async move {
                    let r = dispatch_via_h3(h3, target, sub_body).await;
                    (r, HedgeOutcome::default())
                });
            handles.push((url, layers, h3_handle));
            continue;
        }

        let client = state.client.clone();
        let secondary = secondary_by_primary.get(&url).and_then(|s| s.clone());
        let primary = url.clone();
        let handle = tokio::spawn(async move {
            hedged_post_json(
                &client,
                &primary,
                secondary.as_deref(),
                hedge_after,
                walk_ffn_wire::PATH,
                &sub_body,
            )
            .await
        });
        handles.push((url, layers, handle));
    }

    let mut replies = Vec::with_capacity(handles.len());
    for (url, layers, handle) in handles {
        let (result, outcome) = handle.await.map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("MoE dispatch task join: {e}"),
            )
        })?;
        if let Some(m) = &state.metrics {
            if outcome.fired {
                m.route_hedge_fires_total.inc();
            }
            if outcome.won {
                m.route_hedge_wins_total.inc();
            }
        }
        let body = result.map_err(|e| {
            let (status, message) = e.into_http();
            (
                status,
                format!("MoE sub-request to shard failed: {url}: {message}"),
            )
        })?;
        replies.push(ShardReply { url, layers, body });
    }

    let merged = merge_shard_responses(&replies).map_err(|m| (StatusCode::BAD_GATEWAY, m))?;
    let body = serde_json::to_vec(&merged)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("encode: {e}")))?;
    Ok(Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/json")
        .body(axum::body::Body::from(body))
        .unwrap())
}

/// The caller's request with its layer and expert selection replaced by the
/// `(layer, experts)` one shard owns. Everything else — the residual above
/// all — goes through unchanged.
pub(super) fn expert_subrequest_body(
    request: &Value,
    layer_to_experts: HashMap<usize, Vec<u32>>,
) -> Value {
    let mut entries: Vec<(usize, Vec<u32>)> = layer_to_experts.into_iter().collect();
    entries.sort_unstable();
    let layer_experts: Vec<Value> = entries
        .into_iter()
        .map(|(layer, mut experts)| {
            experts.sort_unstable();
            serde_json::json!({ "layer": layer, "experts": experts })
        })
        .collect();
    let mut body = request.as_object().cloned().unwrap_or_default();
    for selector in ["layer", "layers", "experts"] {
        body.remove(selector);
    }
    body.insert("layer_experts".into(), Value::Array(layer_experts));
    Value::Object(body)
}

/// ADR-0019 — issue one MoE sub-request via the HTTP/3 transport.
///
/// Parses the shard URL (`http://host:port` or `https://host:port`)
/// into the `(SocketAddr, server_name)` pair that
/// [`larql_router_protocol::transport::h3::H3Client::post_json`]
/// expects, serializes the JSON body, and returns the parsed
/// response. Feature-gated under `http3` so the dense build never
/// pays the h3 dispatch cost.
#[cfg(feature = "http3")]
pub(super) async fn dispatch_via_h3(
    client: Arc<larql_router_protocol::transport::h3::H3Client>,
    shard_url: String,
    body: Value,
) -> Result<Value, ShardError> {
    let transport = ShardError::Transport;
    // `shard_url` looks like `http://10.0.0.11:8080` or `http://shard-a:8080`.
    // Strip scheme, split host:port, resolve to a SocketAddr. h3 ignores
    // the URL scheme; what matters is the UDP socket + SNI name.
    let trimmed = shard_url
        .trim_start_matches("https://")
        .trim_start_matches("http://")
        .trim_end_matches('/');
    let (host, port_str) = trimmed
        .rsplit_once(':')
        .ok_or_else(|| transport(format!("shard URL {shard_url:?} missing :port")))?;
    let port: u16 = port_str
        .parse()
        .map_err(|e| transport(format!("shard URL {shard_url:?} bad port: {e}")))?;

    // tokio's resolver: the std one would block this async worker.
    let addr = tokio::net::lookup_host((host, port))
        .await
        .map_err(|e| transport(format!("resolve {host}:{port}: {e}")))?
        .next()
        .ok_or_else(|| transport(format!("no address for {host}:{port}")))?;

    let body_bytes =
        serde_json::to_vec(&body).map_err(|e| transport(format!("encode body: {e}")))?;
    let resp = client
        .post_json(addr, host, walk_ffn_wire::PATH, body_bytes.into())
        .await
        .map_err(|e| transport(format!("h3 post: {e}")))?;
    if !(200..300).contains(&resp.status) {
        return Err(ShardError::from_status(resp.status, &resp.body));
    }
    serde_json::from_slice(&resp.body).map_err(|e| transport(format!("decode response: {e}")))
}

/// Forward raw bytes to a shard, passing the Content-Type header through.
pub(super) async fn proxy_raw(
    client: &reqwest::Client,
    base_url: &str,
    body: Bytes,
    ct: &str,
) -> Result<Response, (StatusCode, String)> {
    let url = format!("{base_url}{}", walk_ffn_wire::PATH);
    let resp = client
        .post(&url)
        .header(reqwest::header::CONTENT_TYPE, ct)
        .body(body.to_vec())
        .send()
        .await
        .map_err(|e| (StatusCode::BAD_GATEWAY, format!("shard {base_url}: {e}")))?;

    let status = resp.status();
    let resp_ct = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("application/json")
        .to_string();
    let resp_bytes = resp
        .bytes()
        .await
        .map_err(|e| (StatusCode::BAD_GATEWAY, format!("read shard response: {e}")))?;

    Ok(Response::builder()
        .status(status.as_u16())
        .header(header::CONTENT_TYPE, resp_ct)
        .body(axum::body::Body::from(resp_bytes))
        .unwrap())
}
