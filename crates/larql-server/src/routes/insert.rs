//! POST /v1/insert — constellation knowledge insertion.
//!
//! Full trace-guided multi-layer insert: forward pass to capture residuals,
//! use as gate vectors, write down vector overrides with target embedding.
//! Supports session isolation via X-Session-Id header.

use std::sync::Arc;

use axum::extract::{Path, State};
use axum::http::HeaderMap;
use axum::Json;
use serde::Deserialize;

use crate::band_utils::{get_layer_bands, INSERT_MODE_CONSTELLATION, INSERT_MODE_EMBEDDING};
use crate::error::ServerError;
use crate::session::extract_session_id;
use crate::state::{elapsed_ms, AppState, LoadedModel};

#[derive(Deserialize, utoipa::ToSchema)]
pub struct InsertRequest {
    pub entity: String,
    pub relation: String,
    pub target: String,
    #[serde(default)]
    pub layer: Option<usize>,
    #[serde(default = "default_alpha")]
    pub alpha: f32,
    #[serde(default = "default_confidence")]
    pub confidence: f32,
}

/// Default `alpha` (down-vector scale on the target embedding) when the
/// request omits it.
const DEFAULT_INSERT_ALPHA: f32 = 0.25;
/// Default `confidence` (stored as the feature's `c_score` and top-k logit)
/// when the request omits it.
const DEFAULT_INSERT_CONFIDENCE: f32 = 0.9;
/// Max gate-matrix rows sampled when estimating the average gate-vector norm
/// used to rescale a residual-derived gate vector.
const GATE_NORM_SAMPLE_CAP: usize = 100;

fn default_alpha() -> f32 {
    DEFAULT_INSERT_ALPHA
}
fn default_confidence() -> f32 {
    DEFAULT_INSERT_CONFIDENCE
}

/// Compute insert layers and residuals from a forward pass.
/// Needs only read access to the patched vindex.
///
/// The caller takes the weights guard, because it has to be the first lock:
/// see [`run_insert`].
fn compute_residuals(
    model: &LoadedModel,
    weights: &larql_inference::ModelWeights,
    patched: &larql_vindex::PatchedVindex,
    req: &InsertRequest,
    insert_layers: &[usize],
) -> Vec<(usize, Vec<f32>)> {
    let prompt = format!(
        "The {} of {} is",
        req.relation.replace(['-', '_'], " "),
        req.entity
    );
    let encoding = match model.tokenizer.encode(prompt.as_str(), true) {
        Ok(e) => e,
        Err(_) => return Vec::new(),
    };
    let token_ids: Vec<u32> = encoding.get_ids().to_vec();

    let walk_ffn = larql_inference::vindex::WalkFfn::new_unlimited_with_trace(weights, patched);
    let _result =
        larql_inference::predict_with_ffn(weights, &model.tokenizer, &token_ids, 1, &walk_ffn);

    walk_ffn
        .take_residuals()
        .into_iter()
        .filter(|(layer, _)| insert_layers.contains(layer))
        .collect()
}

/// Insert features into a PatchedVindex. Mutates patched in place.
fn apply_insert(
    model: &LoadedModel,
    patched: &mut larql_vindex::PatchedVindex,
    req: &InsertRequest,
    insert_layers: &[usize],
    residuals: &[(usize, Vec<f32>)],
) -> (usize, bool) {
    let hidden = model.embeddings.shape()[1];
    let mut inserted = 0usize;

    // Target embedding for down vector
    let target_encoding = match model.tokenizer.encode(req.target.as_str(), false) {
        Ok(e) => e,
        Err(_) => return (0, false),
    };
    let target_ids: Vec<u32> = target_encoding.get_ids().to_vec();
    let target_id = target_ids.first().copied().unwrap_or(0);

    let mut target_embed = vec![0.0f32; hidden];
    for &tok in &target_ids {
        let row = model.embeddings.row(tok as usize);
        for j in 0..hidden {
            target_embed[j] += row[j] * model.embed_scale;
        }
    }
    let n = target_ids.len().max(1) as f32;
    for v in &mut target_embed {
        *v /= n;
    }

    let use_constellation = !residuals.is_empty();

    for &layer in insert_layers {
        let feature = match patched.find_free_feature(layer) {
            Some(f) => f,
            None => continue,
        };

        // Gate vector: residual (constellation) or entity embedding (fallback)
        let gate_vec: Vec<f32> =
            if let Some((_, ref residual)) = residuals.iter().find(|(l, _)| *l == layer) {
                let mut gv = residual.clone();
                if let Some(gate_matrix) = patched.base().gate_vectors_at(layer) {
                    let sample = gate_matrix.nrows().min(GATE_NORM_SAMPLE_CAP);
                    if sample > 0 {
                        let avg_norm: f32 = (0..sample)
                            .map(|i| gate_matrix.row(i).dot(&gate_matrix.row(i)).sqrt())
                            .sum::<f32>()
                            / sample as f32;
                        let res_norm: f32 = gv.iter().map(|v| v * v).sum::<f32>().sqrt();
                        if res_norm > 1e-8 && avg_norm > 0.0 {
                            let scale = avg_norm / res_norm;
                            for v in &mut gv {
                                *v *= scale;
                            }
                        }
                    }
                }
                gv
            } else {
                let enc = match model.tokenizer.encode(req.entity.as_str(), false) {
                    Ok(e) => e,
                    Err(_) => continue,
                };
                let ids = enc.get_ids();
                let mut ev = vec![0.0f32; hidden];
                for &tok in ids {
                    let row = model.embeddings.row(tok as usize);
                    for j in 0..hidden {
                        ev[j] += row[j] * model.embed_scale;
                    }
                }
                let n = ids.len().max(1) as f32;
                for v in &mut ev {
                    *v /= n;
                }
                let norm: f32 = ev.iter().map(|v| v * v).sum::<f32>().sqrt();
                if norm > 1e-8 {
                    for v in &mut ev {
                        *v /= norm;
                    }
                }
                ev
            };

        let down_vec: Vec<f32> = target_embed.iter().map(|v| v * req.alpha).collect();

        let meta = larql_vindex::FeatureMeta {
            top_token: req.target.clone(),
            top_token_id: target_id,
            c_score: req.confidence,
            top_k: vec![larql_models::TopKEntry {
                token: req.target.clone(),
                token_id: target_id,
                logit: req.confidence,
            }],
        };

        patched.insert_feature(layer, feature, gate_vec, meta);
        patched.set_down_vector(layer, feature, down_vec);
        inserted += 1;
    }

    (inserted, use_constellation)
}

/// Lock order: weights, then the session map, then `model.patched`.
/// Inference holds the weights while it waits for the other two, so taking
/// them the other way round stops both requests for good, and every session
/// with them. The forward pass therefore runs under read guards only, and the
/// write guard is held just while the features are written.
fn run_insert(
    state: &AppState,
    model: &LoadedModel,
    req: &InsertRequest,
    session_id: Option<&str>,
) -> Result<serde_json::Value, ServerError> {
    let start = std::time::Instant::now();

    if let Some(layer) = req.layer.filter(|&l| l >= model.config.num_layers) {
        return Err(ServerError::BadRequest(format!(
            "layer {layer} is out of range: model '{}' has {} layers (0-{})",
            model.id,
            model.config.num_layers,
            model.config.num_layers.saturating_sub(1),
        )));
    }

    // Determine insert layers
    let bands = get_layer_bands(model);

    let insert_layers: Vec<usize> = if let Some(l) = req.layer {
        vec![l]
    } else {
        let mid = (bands.knowledge.0 + bands.knowledge.1) / 2;
        (mid..=bands.knowledge.1).collect()
    };

    let (inserted, use_constellation) = if let Some(sid) = session_id {
        insert_into_session(state, model, req, sid, &insert_layers)?
    } else {
        // Global: read from global for residuals, write to global for insert
        let residuals = match residual_weights(model) {
            Some(weights) => {
                let patched = model.patched.blocking_read();
                compute_residuals(model, &weights, &patched, req, &insert_layers)
            }
            None => Vec::new(),
        };

        let mut patched = model.patched.blocking_write();
        let outcome = apply_insert(model, &mut patched, req, &insert_layers, &residuals);
        state.describe_cache.invalidate();
        outcome
    };

    Ok(serde_json::json!({
        "entity": req.entity,
        "relation": req.relation,
        "target": req.target,
        "inserted": inserted,
        "mode": if use_constellation { INSERT_MODE_CONSTELLATION } else { INSERT_MODE_EMBEDDING },
        "alpha": req.alpha,
        "session": session_id,
        "latency_ms": elapsed_ms(start),
    }))
}

/// The weights to compute residuals with, or `None` when this vindex has none
/// to load and the insert uses the entity embedding instead.
fn residual_weights(
    model: &LoadedModel,
) -> Option<std::sync::RwLockReadGuard<'_, larql_inference::ModelWeights>> {
    if !model.config.has_model_weights {
        return None;
    }
    model.get_or_load_weights().ok()
}

fn insert_into_session(
    state: &AppState,
    model: &LoadedModel,
    req: &InsertRequest,
    sid: &str,
    insert_layers: &[usize],
) -> Result<(usize, bool), ServerError> {
    let refused = |e: larql_vindex::VindexError| ServerError::BadRequest(e.to_string());
    let fresh_overlay = || {
        let base = model.patched.blocking_read().base().clone();
        larql_vindex::PatchedVindex::new(base)
    };

    let (residuals, mut fresh) = {
        let weights = residual_weights(model);
        let view = state.sessions.view_blocking(model, Some(sid));
        if view.is_session() {
            let residuals = weights
                .map(|w| compute_residuals(model, &w, &view, req, insert_layers))
                .unwrap_or_default();
            (residuals, None)
        } else {
            drop(view);
            state
                .sessions
                .admit_edit_blocking(sid, &model.id)
                .map_err(refused)?;
            // The session's first edit: the overlay it will get starts from
            // the model's base, so the residuals are read from that too.
            let overlay = fresh_overlay();
            let residuals = weights
                .map(|w| compute_residuals(model, &w, &overlay, req, insert_layers))
                .unwrap_or_default();
            (residuals, Some(overlay))
        }
    };

    loop {
        let mut sessions = state.sessions.sessions_blocking_write();
        let session =
            state
                .sessions
                .bind_in_guard(&mut sessions, sid, &model.id, std::time::Instant::now());
        session.admit_edit_for(&model.id).map_err(refused)?;
        if session.overlay_existing_mut().is_none() {
            match fresh.take() {
                Some(overlay) => session.install_overlay(overlay),
                None => {
                    // The session expired while the residuals were computed.
                    // Read the base again without holding the session map.
                    drop(sessions);
                    fresh = Some(fresh_overlay());
                    continue;
                }
            }
        }
        let patched = session
            .overlay_existing_mut()
            .expect("the overlay was found or installed just above, under this guard");
        return Ok(apply_insert(model, patched, req, insert_layers, &residuals));
    }
}

#[utoipa::path(
    post,
    path = "/v1/insert",
    tag = "inference",
    request_body = InsertRequest,
    responses(
        (status = 200, description = "Constellation insert result", body = crate::openapi::schemas::InsertResponse),
        (status = 400, description = "Bad request", body = crate::error::ErrorBody),
        (status = 500, description = "Internal server error", body = crate::error::ErrorBody),
    ),
)]
pub async fn handle_insert(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<InsertRequest>,
) -> Result<Json<serde_json::Value>, ServerError> {
    state.bump_requests();
    let model = state.model_or_err(None)?;
    let sid = extract_session_id(&headers);
    let state2 = Arc::clone(&state);
    let result =
        crate::work::spawn_blocking(move || run_insert(&state2, &model, &req, sid.as_deref()))
            .await
            .map_err(|e| ServerError::Internal(e.to_string()))??;
    Ok(Json(result))
}

#[utoipa::path(
    post,
    path = "/v1/{model_id}/insert",
    tag = "inference",
    params(("model_id" = String, Path, description = "Id of a loaded vindex.")),
    request_body = InsertRequest,
    responses(
        (status = 200, description = "OK", body = crate::openapi::schemas::InsertResponse),
        (status = 400, description = "Bad request", body = crate::error::ErrorBody),
        (status = 404, description = "Not found", body = crate::error::ErrorBody),
    ),
)]
pub async fn handle_insert_multi(
    State(state): State<Arc<AppState>>,
    Path(model_id): Path<String>,
    headers: HeaderMap,
    Json(req): Json<InsertRequest>,
) -> Result<Json<serde_json::Value>, ServerError> {
    state.bump_requests();
    let model = state.model_or_err(Some(&model_id))?;
    let sid = extract_session_id(&headers);
    let state2 = Arc::clone(&state);
    let result =
        crate::work::spawn_blocking(move || run_insert(&state2, &model, &req, sid.as_deref()))
            .await
            .map_err(|e| ServerError::Internal(e.to_string()))??;
    Ok(Json(result))
}
