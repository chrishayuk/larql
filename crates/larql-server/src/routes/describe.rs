//! GET /v1/describe — query all knowledge edges for an entity.

use std::collections::HashMap;
use std::sync::Arc;

use axum::extract::{Path, Query, State};
use axum::http::header::{CACHE_CONTROL, ETAG, IF_NONE_MATCH, VARY};
use axum::http::{HeaderMap, HeaderName, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Deserialize;

use crate::band_utils::{
    filter_layers_by_band, get_layer_bands, BAND_KNOWLEDGE, PROBE_RELATION_SOURCE,
};
use crate::error::ServerError;
use crate::state::{elapsed_ms, AppState, LoadedModel};

const DESCRIBE_CACHE_CONTROL: &str = "public, max-age=86400";
/// An answer read from one session's overlay is that client's alone.
const SESSION_DESCRIBE_CACHE_CONTROL: &str = "private, no-store";

/// The caching headers of a describe answer. It depends on the session
/// header, so a shared cache must key on that too.
fn caching_headers(etag: String, from_session: bool) -> [(HeaderName, String); 3] {
    let cache_control = if from_session {
        SESSION_DESCRIBE_CACHE_CONTROL
    } else {
        DESCRIBE_CACHE_CONTROL
    };
    [
        (ETAG, etag),
        (CACHE_CONTROL, cache_control.into()),
        (VARY, crate::session::HEADER_SESSION_ID.into()),
    ]
}

#[derive(Deserialize, utoipa::IntoParams)]
#[into_params(parameter_in = Query)]
pub struct DescribeParams {
    /// Entity to describe, e.g. `France`.
    pub entity: String,
    /// Layer band to scan: `knowledge` (default), `syntax`, `output`, or `all`.
    #[serde(default = "default_band")]
    pub band: String,
    /// Include low-score edges in the response.
    #[serde(default)]
    pub verbose: bool,
    /// Maximum number of edges to return.
    #[serde(default = "default_limit")]
    pub limit: usize,
    /// Minimum gate score to include an edge.
    #[serde(default = "default_min_score")]
    pub min_score: f32,
}

fn default_band() -> String {
    BAND_KNOWLEDGE.into()
}
/// Rows returned when a request omits `limit`.
pub(crate) const DEFAULT_DESCRIBE_LIMIT: usize = 20;

fn default_limit() -> usize {
    DEFAULT_DESCRIBE_LIMIT
}
fn default_min_score() -> f32 {
    5.0
}

/// The edges for one entity, and whether they were read from a session's own
/// overlay (such a result is that session's, and is never cached).
fn describe_entity(
    sessions: &crate::session::SessionManager,
    session_id: Option<&str>,
    model: &LoadedModel,
    params: &DescribeParams,
) -> Result<(serde_json::Value, bool), ServerError> {
    crate::routes::limits::within(
        "limit",
        params.limit,
        crate::routes::limits::MAX_RESULT_ROWS,
    )
    .map_err(ServerError::BadRequest)?;
    let start = std::time::Instant::now();

    let encoding = model
        .tokenizer
        .encode(params.entity.as_str(), false)
        .map_err(|e| ServerError::Internal(format!("tokenize error: {e}")))?;
    let token_ids: Vec<u32> = encoding.get_ids().to_vec();

    if token_ids.is_empty() {
        // Nothing was read from any overlay: the answer is the same for all.
        return Ok((
            serde_json::json!({
                "entity": params.entity,
                "model": model.config.model,
                "edges": [],
                "latency_ms": 0.0,
            }),
            false,
        ));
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

    let bands = get_layer_bands(model);

    let patched = sessions.view_blocking(model, session_id);
    let from_session = patched.is_session();
    let all_layers = patched.loaded_layers();

    let scan_layers = filter_layers_by_band(all_layers, &params.band, &bands);

    let trace = patched.walk(&query, &scan_layers, params.limit);

    // Aggregate edges by target token (same logic as LQL DESCRIBE).
    struct EdgeInfo {
        gate: f32,
        layers: Vec<usize>,
        count: usize,
        original: String,
        also: Vec<String>,
        best_layer: usize,
        best_feature: usize,
    }

    let entity_lower = params.entity.to_lowercase();
    let mut edges: HashMap<String, EdgeInfo> = HashMap::new();

    for (layer_idx, hits) in &trace.layers {
        for hit in hits {
            if hit.gate_score < params.min_score {
                continue;
            }

            let tok = &hit.meta.top_token;
            let tok_trimmed = tok.trim();
            if tok_trimmed.is_empty() || tok_trimmed.len() < 2 {
                continue;
            }
            if tok_trimmed.to_lowercase() == entity_lower {
                continue;
            }

            let also: Vec<String> = hit
                .meta
                .top_k
                .iter()
                .filter(|t| {
                    let tt = t.token.trim();
                    tt.to_lowercase() != tok.to_lowercase()
                        && tt.to_lowercase() != entity_lower
                        && tt.len() >= 2
                        && t.logit > 0.0
                })
                .take(3)
                .map(|t| t.token.trim().to_string())
                .collect();

            let key = tok.to_lowercase();
            let entry = edges.entry(key).or_insert_with(|| EdgeInfo {
                gate: 0.0,
                layers: Vec::new(),
                best_feature: hit.feature,
                count: 0,
                original: tok_trimmed.to_string(),
                also,
                best_layer: *layer_idx,
            });

            if hit.gate_score > entry.gate {
                entry.gate = hit.gate_score;
                entry.best_layer = *layer_idx;
                entry.best_feature = hit.feature;
            }
            if !entry.layers.contains(layer_idx) {
                entry.layers.push(*layer_idx);
            }
            entry.count += 1;
        }
    }

    let mut ranked: Vec<&EdgeInfo> = edges.values().collect();
    ranked.sort_by(|a, b| {
        b.gate
            .partial_cmp(&a.gate)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    ranked.truncate(params.limit);

    let edge_json: Vec<serde_json::Value> = ranked
        .iter()
        .map(|info| {
            let min_l = *info.layers.iter().min().unwrap_or(&0);
            let max_l = *info.layers.iter().max().unwrap_or(&0);

            let mut edge = serde_json::json!({
                "target": info.original,
                "gate_score": (info.gate * 10.0).round() / 10.0,
                "layer": info.best_layer,
            });

            // Probe-confirmed relation label.
            if let Some(label) = model
                .probe_labels
                .get(&(info.best_layer, info.best_feature))
            {
                edge["relation"] = serde_json::json!(label);
                edge["source"] = serde_json::json!(PROBE_RELATION_SOURCE);
            }

            if params.verbose {
                edge["layer_max"] = serde_json::json!(max_l);
                edge["layer_min"] = serde_json::json!(min_l);
                edge["count"] = serde_json::json!(info.count);
            }

            if !info.also.is_empty() {
                edge["also"] = serde_json::json!(info.also);
            }

            edge
        })
        .collect();

    Ok((
        serde_json::json!({
            "entity": params.entity,
            "model": model.config.model,
            "edges": edge_json,
            "latency_ms": elapsed_ms(start),
        }),
        from_session,
    ))
}

async fn describe_with_cache(
    state: &Arc<AppState>,
    model: &Arc<LoadedModel>,
    headers: &HeaderMap,
    params: DescribeParams,
) -> Result<Response, ServerError> {
    // A session with its own patches reads its own overlay; the cache holds
    // only what the shared overlay answered, so such a request skips it.
    let session_id = crate::session::extract_session_id(headers);
    let reads_a_session = state
        .sessions
        .has_patched_view(model, session_id.as_deref())
        .await;

    // Check cache.
    let cache_key = if state.describe_cache.is_enabled() && !reads_a_session {
        let key = state.describe_cache.key(
            &model.id,
            &params.entity,
            &params.band,
            params.limit,
            params.min_score,
            params.verbose,
        );
        if let Some(cached) = state.describe_cache.get(&key) {
            let etag = crate::etag::compute_etag(&cached);
            let if_none_match = headers.get(IF_NONE_MATCH).and_then(|v| v.to_str().ok());
            if crate::etag::matches_etag(if_none_match, &etag) {
                let headers = caching_headers(etag, false);
                return Ok((StatusCode::NOT_MODIFIED, headers).into_response());
            }
            return Ok((caching_headers(etag, false), Json(cached)).into_response());
        }
        Some(key)
    } else {
        None
    };

    let model = Arc::clone(model);
    let sessions_of = Arc::clone(state);
    let (result, from_session) = tokio::task::spawn_blocking(move || {
        describe_entity(
            &sessions_of.sessions,
            session_id.as_deref(),
            &model,
            &params,
        )
    })
    .await
    .map_err(|e| ServerError::Internal(e.to_string()))??;

    // Store in cache. A session patched after the check above was still
    // read from its own overlay; that answer is not the shared one.
    if let Some(key) = cache_key.filter(|_| !from_session) {
        state.describe_cache.put(key, result.clone());
    }

    let etag = crate::etag::compute_etag(&result);
    Ok((caching_headers(etag, from_session), Json(result)).into_response())
}

#[utoipa::path(
    get,
    path = "/v1/describe",
    tag = "browse",
    params(DescribeParams),
    responses(
        (status = 200, description = "Edges for the queried entity", body = crate::openapi::schemas::DescribeResponse),
        (status = 304, description = "Not modified (ETag match)"),
        (status = 400, description = "Bad request", body = crate::error::ErrorBody),
        (status = 404, description = "Not found", body = crate::error::ErrorBody),
        (status = 500, description = "Internal server error", body = crate::error::ErrorBody),
    ),
)]
pub async fn handle_describe(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(params): Query<DescribeParams>,
) -> Result<Response, ServerError> {
    state.bump_requests();
    let model = state.model_or_err(None)?;
    describe_with_cache(&state, &model, &headers, params).await
}

#[utoipa::path(
    get,
    path = "/v1/{model_id}/describe",
    tag = "browse",
    params(
        ("model_id" = String, Path, description = "Id of a loaded vindex."),
        DescribeParams,
    ),
    responses(
        (status = 200, description = "OK", body = crate::openapi::schemas::DescribeResponse),
        (status = 304, description = "Not modified"),
        (status = 400, description = "Bad request", body = crate::error::ErrorBody),
        (status = 404, description = "Not found", body = crate::error::ErrorBody),
        (status = 500, description = "Internal server error", body = crate::error::ErrorBody),
    ),
)]
pub async fn handle_describe_multi(
    State(state): State<Arc<AppState>>,
    Path(model_id): Path<String>,
    headers: HeaderMap,
    Query(params): Query<DescribeParams>,
) -> Result<Response, ServerError> {
    state.bump_requests();
    let model = state.model_or_err(Some(&model_id))?;
    describe_with_cache(&state, &model, &headers, params).await
}
