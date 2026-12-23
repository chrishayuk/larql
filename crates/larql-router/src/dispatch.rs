//! Pure helpers for the HTTP fan-out path. The actual reqwest calls live
//! in `hedged_post_json`; this module owns:
//!   * `resolve_static_only` — static shard route lookup for every layer
//!   * `group_layers_by_url` — partition `(layer, url)` resolutions by shard
//!   * `build_subrequest_body` — set `layer`/`layers` for a per-shard body
//!   * `merge_shard_responses` — fold a list of shard JSON responses into
//!     the unified `{results, latency_ms}` envelope, refusing a short one
//!   * `unique_candidate_urls` — dedup grid + static URLs for `/v1/stats`
//!
//! Each is exercised by unit tests in this file.

use std::collections::HashMap;

use axum::http::StatusCode;
use serde_json::Value;

use crate::exposure::SHARD_KEY_FLAG;
use crate::shards::{find_shard_for_layer, Shard};

/// Resolve every entry in `layers` against the static shard list. Returns
/// `Ok(layer → url)` or `Err(first uncovered layer)`. Used as the static-
/// only fallback in `AppState::resolve_all`.
pub fn resolve_static_only(
    shards: &[Shard],
    layers: &[usize],
) -> Result<HashMap<usize, String>, usize> {
    let mut out = HashMap::with_capacity(layers.len());
    for &layer in layers {
        match find_shard_for_layer(shards, layer) {
            Some(s) => {
                out.insert(layer, s.url.clone());
            }
            None => return Err(layer),
        }
    }
    Ok(out)
}

/// Partition a `(layer → url)` resolution map into a `(url → [layer])`
/// inverse so each shard receives one combined request instead of N
/// independent ones. Order within each group is not stable across calls
/// (HashMap iteration); the caller sorts the final results by layer.
pub fn group_layers_by_url(layer_urls: &HashMap<usize, String>) -> HashMap<String, Vec<usize>> {
    let mut by_url: HashMap<String, Vec<usize>> = HashMap::new();
    for (&layer, url) in layer_urls {
        by_url.entry(url.clone()).or_default().push(layer);
    }
    by_url
}

/// Build the JSON body for a single shard's portion of a fan-out request.
/// Mutates `template` in place by setting `layer` (single-layer case) or
/// `layers` (multi-layer case) and removing the other field, so the shard
/// sees exactly one of the two.
pub fn build_subrequest_body(template: &Value, shard_layers: &[usize]) -> Value {
    let mut body = template.clone();
    let obj = body
        .as_object_mut()
        .expect("template must be a JSON object");
    if shard_layers.len() == 1 {
        obj.insert("layer".into(), Value::from(shard_layers[0]));
        obj.remove("layers");
    } else {
        obj.insert(
            "layers".into(),
            Value::Array(shard_layers.iter().map(|&l| Value::from(l)).collect()),
        );
        obj.remove("layer");
    }
    body
}

/// One shard's successful answer, with the layers it was asked for.
#[derive(Debug, Clone)]
pub struct ShardReply {
    pub url: String,
    pub layers: Vec<usize>,
    pub body: Value,
}

/// Merge per-shard JSON responses into the unified
/// `{"results": [...], "latency_ms": max}` envelope. Result rows are
/// sorted by `layer` ascending so the client can rely on a stable order.
///
/// Every shard must have answered exactly the layers it was asked for: a
/// merge with a row missing would hand the client a short result it cannot
/// tell from a complete one. `Err` names the shard and the difference.
pub fn merge_shard_responses(replies: &[ShardReply]) -> Result<Value, String> {
    let mut all_results: Vec<Value> = Vec::new();
    let mut max_latency: f64 = 0.0;

    for reply in replies {
        let body = &reply.body;
        // A single-layer response is one row, not a `results` array.
        let rows: &[Value] = match body.get("results").and_then(|v| v.as_array()) {
            Some(rows) => rows,
            None => std::slice::from_ref(body),
        };
        let mut answered: Vec<Option<u64>> = rows
            .iter()
            .map(|row| row.get("layer").and_then(|v| v.as_u64()))
            .collect();
        answered.sort_unstable();
        let mut asked: Vec<Option<u64>> = reply.layers.iter().map(|&l| Some(l as u64)).collect();
        asked.sort_unstable();
        if answered != asked {
            let named: Vec<u64> = answered.into_iter().flatten().collect();
            return Err(format!(
                "shard {} was asked for layers {:?} and answered layers {named:?}",
                reply.url, reply.layers
            ));
        }
        all_results.extend(rows.iter().cloned());
        if let Some(ms) = body.get("latency_ms").and_then(|v| v.as_f64()) {
            max_latency = max_latency.max(ms);
        }
    }
    all_results.sort_by_key(|r| r.get("layer").and_then(|v| v.as_u64()).unwrap_or(0));
    Ok(serde_json::json!({
        "results": all_results,
        "latency_ms": round_to_tenth(max_latency),
    }))
}

fn round_to_tenth(x: f64) -> f64 {
    (x * 10.0).round() / 10.0
}

/// ADR-0021 — outcome of a (possibly hedged) sub-request. The caller
/// uses these flags to bump the two ADR-0021 counters without having
/// to pass metrics handles down into the helper.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HedgeOutcome {
    /// True when the secondary replica was actually dispatched (the
    /// primary's reply didn't arrive within `hedge_after`).
    pub fired: bool,
    /// True when the secondary's reply beat the primary's. Implies
    /// `fired`. Used to compute the wins/fires ratio in metrics.
    pub won: bool,
}

/// Longest shard error text copied into the router's own error reply.
const MAX_SHARD_ERROR_CHARS: usize = 1024;

/// Why a shard sub-request produced no result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShardError {
    /// No usable HTTP answer: connect, timeout, protocol or body decode.
    Transport(String),
    /// The shard answered with a non-2xx status.
    Status { status: u16, message: String },
}

impl ShardError {
    /// Build from a non-2xx answer. larql-server errors are
    /// `{"error": "..."}`; any other body is quoted as text.
    pub fn from_status(status: u16, body: &[u8]) -> Self {
        let message = serde_json::from_slice::<Value>(body)
            .ok()
            .and_then(|v| Some(v.get("error")?.as_str()?.to_string()))
            .unwrap_or_else(|| String::from_utf8_lossy(body).into_owned());
        Self::Status {
            status,
            message: message.chars().take(MAX_SHARD_ERROR_CHARS).collect(),
        }
    }

    /// The status and message to answer the client with. A shard's own
    /// 4xx/5xx passes through. Its 401/403 does not: that is about the
    /// router's credential, and forwarding it would tell the client its
    /// own key is wrong.
    pub fn into_http(self) -> (StatusCode, String) {
        match self {
            Self::Transport(message) => (StatusCode::BAD_GATEWAY, message),
            Self::Status { status, message } => match StatusCode::from_u16(status) {
                Ok(s @ (StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN)) => (
                    StatusCode::BAD_GATEWAY,
                    format!(
                        "shard refused the router's credential (HTTP {s}); start the router \
                         with the shards' API key ({SHARD_KEY_FLAG})"
                    ),
                ),
                Ok(s) if s.is_client_error() || s.is_server_error() => (s, message),
                _ => (
                    StatusCode::BAD_GATEWAY,
                    format!("unexpected HTTP {status} from shard: {message}"),
                ),
            },
        }
    }
}

/// POST `body` and parse a 2xx JSON answer; anything else is an error.
async fn post_json(client: &reqwest::Client, url: &str, body: &Value) -> Result<Value, ShardError> {
    let transport = |e: reqwest::Error| ShardError::Transport(e.to_string());
    let response = client
        .post(url)
        .json(body)
        .send()
        .await
        .map_err(transport)?;
    let status = response.status();
    let bytes = response.bytes().await.map_err(transport)?;
    if !status.is_success() {
        return Err(ShardError::from_status(status.as_u16(), &bytes));
    }
    serde_json::from_slice(&bytes)
        .map_err(|e| ShardError::Transport(format!("decode response from {url}: {e}")))
}

/// ADR-0021 — race a primary HTTP POST against a delayed secondary.
///
/// Sends `body` to `primary_url`. If the primary hasn't responded
/// within `hedge_after`, dispatches the same request to
/// `secondary_url` and returns whichever succeeds first: a replica that
/// answers with an error does not win over one still working. When both
/// fail, the first failure is returned. When `secondary_url` is `None` or
/// `hedge_after` is `None`, behaves exactly like a single POST to
/// `primary_url` (no hedging).
///
/// `target_path` is appended to both URLs (e.g. `/v1/walk-ffn`). The
/// returned `Value` is the parsed JSON body of the winning response.
/// `HedgeOutcome` lets the caller bump the right metrics.
pub async fn hedged_post_json(
    client: &reqwest::Client,
    primary_url: &str,
    secondary_url: Option<&str>,
    hedge_after: Option<std::time::Duration>,
    target_path: &str,
    body: &serde_json::Value,
) -> (Result<serde_json::Value, ShardError>, HedgeOutcome) {
    let primary_target = format!("{primary_url}{target_path}");
    let primary_fut = post_json(client, &primary_target, body);

    let (Some(secondary_url), Some(hedge_after)) = (secondary_url, hedge_after) else {
        return (primary_fut.await, HedgeOutcome::default());
    };

    // Primary first; if it lands before the deadline we never hedge.
    tokio::pin!(primary_fut);
    let sleeper = tokio::time::sleep(hedge_after);
    tokio::pin!(sleeper);

    tokio::select! {
        biased;
        result = &mut primary_fut => {
            return (result, HedgeOutcome::default());
        }
        _ = &mut sleeper => {
            // Hedge: race primary vs newly-dispatched secondary.
        }
    }

    let secondary_target = format!("{secondary_url}{target_path}");
    let secondary_fut = post_json(client, &secondary_target, body);
    tokio::pin!(secondary_fut);

    let (first, secondary_first) = tokio::select! {
        biased;
        result = &mut primary_fut => (result, false),
        result = &mut secondary_fut => (result, true),
    };
    let outcome = |won| HedgeOutcome { fired: true, won };
    if first.is_ok() {
        return (first, outcome(secondary_first));
    }
    let second = if secondary_first {
        primary_fut.await
    } else {
        secondary_fut.await
    };
    if second.is_ok() {
        (second, outcome(!secondary_first))
    } else {
        (first, outcome(secondary_first))
    }
}

/// Build a deduped list of candidate shard URLs from the grid + static
/// pool. Grid URLs come first so a healthy grid is queried before any
/// stale static config.
pub fn unique_candidate_urls(grid_urls: Vec<String>, static_shards: &[Shard]) -> Vec<String> {
    let mut out: Vec<String> = Vec::with_capacity(grid_urls.len() + static_shards.len());
    for url in grid_urls {
        if !out.contains(&url) {
            out.push(url);
        }
    }
    for s in static_shards {
        if !out.contains(&s.url) {
            out.push(s.url.clone());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shards::parse_shards;
    use serde_json::json;

    // ── resolve_static_only ──────────────────────────────────────────────

    #[test]
    fn resolve_static_only_returns_url_per_layer() {
        let shards = parse_shards("0-4=http://a,5-9=http://b").unwrap();
        let map = resolve_static_only(&shards, &[0, 5, 9]).unwrap();
        assert_eq!(map.len(), 3);
        assert_eq!(map[&0], "http://a");
        assert_eq!(map[&5], "http://b");
        assert_eq!(map[&9], "http://b");
    }

    #[test]
    fn resolve_static_only_returns_err_on_first_uncovered_layer() {
        let shards = parse_shards("0-4=http://a").unwrap();
        let err = resolve_static_only(&shards, &[0, 1, 7]).unwrap_err();
        assert_eq!(err, 7);
    }

    #[test]
    fn resolve_static_only_empty_request_returns_empty_map() {
        let shards = parse_shards("0-4=http://a").unwrap();
        let map = resolve_static_only(&shards, &[]).unwrap();
        assert!(map.is_empty());
    }

    // ── group_layers_by_url ──────────────────────────────────────────────

    #[test]
    fn group_layers_by_url_collapses_per_shard() {
        let mut input = HashMap::new();
        input.insert(0, "http://a".to_string());
        input.insert(1, "http://a".to_string());
        input.insert(2, "http://b".to_string());
        let grouped = group_layers_by_url(&input);
        assert_eq!(grouped.len(), 2);
        let mut a = grouped["http://a"].clone();
        a.sort();
        assert_eq!(a, vec![0, 1]);
        assert_eq!(grouped["http://b"], vec![2]);
    }

    #[test]
    fn group_layers_by_url_empty_input_yields_empty_output() {
        let grouped = group_layers_by_url(&HashMap::new());
        assert!(grouped.is_empty());
    }

    // ── build_subrequest_body ────────────────────────────────────────────

    #[test]
    fn build_body_single_layer_sets_layer_field() {
        let tmpl = json!({"prompt": "hi", "layer": 99, "layers": [99]});
        let body = build_subrequest_body(&tmpl, &[3]);
        assert_eq!(body["layer"], 3);
        assert!(body.get("layers").is_none(), "layers must be removed");
        assert_eq!(body["prompt"], "hi");
    }

    #[test]
    fn build_body_multi_layer_sets_layers_array() {
        let tmpl = json!({"prompt": "hi", "layer": 99, "layers": [99]});
        let body = build_subrequest_body(&tmpl, &[1, 3, 5]);
        assert_eq!(body["layers"], json!([1, 3, 5]));
        assert!(body.get("layer").is_none(), "layer must be removed");
    }

    #[test]
    #[should_panic(expected = "template must be a JSON object")]
    fn build_body_panics_on_non_object_template() {
        let tmpl = json!([1, 2, 3]);
        let _ = build_subrequest_body(&tmpl, &[0]);
    }

    // ── merge_shard_responses ────────────────────────────────────────────

    fn reply(layers: &[usize], body: Value) -> ShardReply {
        ShardReply {
            url: "http://shard".into(),
            layers: layers.to_vec(),
            body,
        }
    }

    #[test]
    fn merge_combines_results_arrays_and_takes_max_latency() {
        let a = json!({
            "results": [{"layer": 1, "v": 2}, {"layer": 0, "v": 1}],
            "latency_ms": 10.0,
        });
        let b = json!({
            "results": [{"layer": 2, "v": 3}],
            "latency_ms": 15.2,
        });
        let merged = merge_shard_responses(&[reply(&[0, 1], a), reply(&[2], b)]).unwrap();
        let results = merged["results"].as_array().unwrap();
        assert_eq!(results.len(), 3);
        // Sorted by layer ascending.
        assert_eq!(results[0]["layer"], 0);
        assert_eq!(results[1]["layer"], 1);
        assert_eq!(results[2]["layer"], 2);
        assert!((merged["latency_ms"].as_f64().unwrap() - 15.2).abs() < 1e-9);
    }

    #[test]
    fn merge_handles_responses_with_no_results_array() {
        // Some shard responses are a single layer's row, not a results array.
        let a = json!({"layer": 5, "value": "x"});
        let b = json!({"results": [{"layer": 1, "v": 1}]});
        let merged = merge_shard_responses(&[reply(&[5], a), reply(&[1], b)]).unwrap();
        let results = merged["results"].as_array().unwrap();
        assert_eq!(results.len(), 2);
        assert_eq!(results[0]["layer"], 1);
        assert_eq!(results[1]["layer"], 5);
    }

    #[test]
    fn merge_refuses_a_shard_that_did_not_answer_its_layers() {
        let good = json!({"results": [{"layer": 0, "v": 1}]});
        for bad in [
            json!({"unrelated": "junk"}),
            json!({"results": []}),
            json!({"results": [{"layer": 3}]}),
            json!({"results": [{"layer": 3}, {"layer": 3}]}),
            json!({"results": [{"layer": 3}, {"v": 1}]}),
        ] {
            let err = merge_shard_responses(&[reply(&[0], good.clone()), reply(&[3, 4], bad)])
                .unwrap_err();
            assert!(err.contains("asked for layers [3, 4]"), "{err}");
        }
    }

    #[test]
    fn merge_empty_returns_empty_results_and_zero_latency() {
        let merged = merge_shard_responses(&[]).unwrap();
        assert_eq!(merged["results"].as_array().unwrap().len(), 0);
        assert_eq!(merged["latency_ms"], 0.0);
    }

    #[test]
    fn merge_rounds_latency_to_one_decimal() {
        let a = json!({"layer": 0, "latency_ms": 12.3456});
        let merged = merge_shard_responses(&[reply(&[0], a)]).unwrap();
        assert!((merged["latency_ms"].as_f64().unwrap() - 12.3).abs() < 1e-9);
    }

    // ── ShardError ───────────────────────────────────────────────────────

    #[test]
    fn a_shard_error_keeps_its_status_and_message() {
        let e = ShardError::from_status(503, br#"{"error":"weights not loaded"}"#);
        assert_eq!(
            e.into_http(),
            (
                StatusCode::SERVICE_UNAVAILABLE,
                "weights not loaded".to_string()
            )
        );
        let (status, message) = ShardError::from_status(500, b"plain text").into_http();
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(message, "plain text");
    }

    #[test]
    fn a_shard_credential_refusal_or_redirect_is_a_bad_gateway() {
        for status in [401, 403] {
            let (code, message) = ShardError::from_status(status, b"").into_http();
            assert_eq!(code, StatusCode::BAD_GATEWAY);
            assert!(message.contains(SHARD_KEY_FLAG), "{message}");
        }
        let (code, message) = ShardError::from_status(307, b"").into_http();
        assert_eq!(code, StatusCode::BAD_GATEWAY);
        assert!(message.contains("307"), "{message}");
    }

    // ── unique_candidate_urls ────────────────────────────────────────────

    #[test]
    fn unique_candidates_grid_urls_come_first() {
        let shards = parse_shards("0-1=http://b,2-3=http://c").unwrap();
        let grid = vec!["http://a".to_string(), "http://b".to_string()];
        let out = unique_candidate_urls(grid, &shards);
        assert_eq!(out, vec!["http://a", "http://b", "http://c"]);
    }

    #[test]
    fn unique_candidates_dedup_within_grid_and_against_static() {
        let shards = parse_shards("0-1=http://a").unwrap();
        let grid = vec![
            "http://a".to_string(),
            "http://a".to_string(),
            "http://b".to_string(),
        ];
        let out = unique_candidate_urls(grid, &shards);
        assert_eq!(out, vec!["http://a", "http://b"]);
    }

    #[test]
    fn unique_candidates_empty_grid_returns_static_only() {
        let shards = parse_shards("0-1=http://a,2-3=http://b").unwrap();
        let out = unique_candidate_urls(Vec::new(), &shards);
        assert_eq!(out, vec!["http://a", "http://b"]);
    }

    #[test]
    fn unique_candidates_empty_inputs_yields_empty_output() {
        let out = unique_candidate_urls(Vec::new(), &[]);
        assert!(out.is_empty());
    }

    // ── round_to_tenth ───────────────────────────────────────────────────

    #[test]
    fn round_to_tenth_examples() {
        assert!((round_to_tenth(1.249) - 1.2).abs() < 1e-9);
        assert!((round_to_tenth(1.25) - 1.3).abs() < 1e-9);
        assert_eq!(round_to_tenth(0.0), 0.0);
    }
}
