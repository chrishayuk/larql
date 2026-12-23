//! `POST`/`DELETE /v1/runtime/model` — dynamic single-model lifecycle.
//!
//! Implements the invariant `state::lifecycle` exists to protect
//! (`docs/runtime-lifecycle-design.md` §3-4, §7): this endpoint only
//! ever works on a `SingleModel`-topology server, and only ever keeps
//! the bound count at 0 or 1. `AppState::validate_lifecycle_mutation`
//! is checked first, before anything else — a `MultiModel`-topology
//! boot refuses both verbs outright.
//!
//! Deliberately boring transitions:
//!
//! ```text
//! POST   idle -> loading -> ready
//!        ready + same path  -> idempotent success
//!        ready + other path -> reject (no atomic replacement —
//!                               DELETE the old one, then POST the new)
//!
//! DELETE ready -> unloading/draining -> idle
//!        idle -> idempotent success
//! ```
//!
//! The unload sequence, in order:
//! 1. Remove the `Arc` from `ModelSet` — this alone stops any *new*
//!    request from resolving to the model (`AppState::model`/`served`
//!    read the set fresh every time); an *existing* in-flight request
//!    keeps working off its own cloned `Arc`, memory-safe by
//!    construction (`docs/runtime-lifecycle-design.md` §1).
//! 2. Wait until no request holds the removed model any more, or a
//!    timeout elapses.
//! 3. On success: invalidate every session and KV-cache entry tied to
//!    the model's id (`docs/runtime-lifecycle-design.md` §1's
//!    id-reuse trap) — on *every* successful unload, not only a
//!    reload, so nothing survives the lifetime of the binding that
//!    produced it.
//! 4. On drain timeout: fail closed. Put the `Arc` back exactly where
//!    it came from, report the model still bound, and refuse — never
//!    claim "unloaded" while a generation might still hold the
//!    weights. The drain does not cut a client's generation short, so
//!    "the drain timed out" is reported as a conflict, not silently
//!    overridden.
//!
//! Both transitions run in a task of their own, so a client that
//! disconnects does not stop one half-way.

use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;

use axum::extract::State;
use axum::Extension;
use axum::Json;
use serde::Deserialize;
use utoipa::ToSchema;

use crate::bootstrap::{LoadedArtifact, RuntimeLoadPolicy};
use crate::error::ServerError;
use crate::state::{AppState, LifecycleState, LoadDecision, ServedModel, UnloadDecision};

use super::runtime::runtime_snapshot;

/// How long `DELETE` waits for a bound model's in-flight generations
/// to reach zero before refusing and leaving it bound. The same order
/// of magnitude as `--infer-timeout`'s own default (60s) — this
/// codebase already accepts that a single generation may legitimately
/// run that long, so unload has to tolerate it too, not the much
/// shorter GT6 walk-ffn drain window (30s, tuned for single-layer
/// compute, not end-to-end generation). Not yet CLI-configurable —
/// follow-up if a fixed default proves wrong in practice.
const UNLOAD_DRAIN_TIMEOUT: Duration = Duration::from_secs(60);

/// How often the drain loop re-checks the in-flight counter.
const UNLOAD_POLL_INTERVAL: Duration = Duration::from_millis(50);

#[derive(Deserialize, ToSchema)]
pub struct LoadModelRequest {
    /// Filesystem path to a VINDEX2 or VINDEX3 container — the same
    /// path `--vindex-path` already accepts. No registry/name
    /// resolution yet (`docs/runtime-lifecycle-design.md`'s explicit
    /// non-goals for this rung).
    pub path: String,
    /// VINDEX3 backend; defaults to CPU. Refused for V2 when set to Metal.
    #[serde(default)]
    pub backend: crate::vindex3::V3Backend,
}

fn model_id_of(model: &ServedModel) -> &str {
    match model {
        ServedModel::V2(m) => &m.id,
        ServedModel::V3(m) => &m.id,
    }
}

fn path_of(model: &ServedModel) -> &Path {
    match model {
        ServedModel::V2(m) => &m.path,
        ServedModel::V3(m) => &m.path,
    }
}

/// A cheap, non-blocking read of how much is still running on `model`, a
/// model already taken out of the set.
///
/// The request counters cover only the routes that maintain one (walk-ffn and
/// experts on V2, generation on V3). Every request, though, holds an `Arc` of
/// the model for as long as it computes, its blocking thread included, so the
/// handles beside `model` itself count the rest.
fn in_flight_count(model: &ServedModel) -> u32 {
    let (counted, handles) = match model {
        ServedModel::V2(m) => (
            m.requests_in_flight.load(Ordering::Relaxed),
            Arc::strong_count(m),
        ),
        ServedModel::V3(m) => (m.requests_in_flight(), Arc::strong_count(m)),
    };
    let others = u32::try_from(handles.saturating_sub(1)).unwrap_or(u32::MAX);
    counted.max(others)
}

/// Poll `model`'s in-flight counter until it reaches zero or `timeout`
/// elapses. Returns whether it drained. A parameter rather than the
/// module constant so tests can exercise the timeout path in
/// milliseconds instead of really waiting a minute.
async fn drain(model: &ServedModel, timeout: Duration) -> bool {
    let deadline = tokio::time::Instant::now() + timeout;
    loop {
        if in_flight_count(model) == 0 {
            return true;
        }
        if tokio::time::Instant::now() >= deadline {
            return false;
        }
        tokio::time::sleep(UNLOAD_POLL_INTERVAL).await;
    }
}

#[utoipa::path(
    post,
    path = "/v1/runtime/model",
    tag = "admin",
    request_body = LoadModelRequest,
    responses(
        (status = 200, description = "Loaded (or already bound to the same path) — runtime snapshot", body = crate::openapi::schemas::RuntimeResponse),
        (status = 400, body = crate::error::ErrorBody, description = "The path does not produce a loadable model"),
        (status = 409, body = crate::error::ErrorBody, description = "A load/unload is already in progress, a different model is already bound, or this server's topology does not support dynamic lifecycle"),
    ),
)]
pub async fn handle_load_model(
    State(state): State<Arc<AppState>>,
    policy: Option<Extension<RuntimeLoadPolicy>>,
    Json(req): Json<LoadModelRequest>,
) -> Result<Json<serde_json::Value>, ServerError> {
    state.bump_requests();
    let policy = policy.map(|Extension(policy)| policy).unwrap_or_default();
    let task_state = Arc::clone(&state);
    run_to_end(
        &state,
        async move { load_model(&task_state, req, policy).await },
    )
    .await
}

#[utoipa::path(
    delete,
    path = "/v1/runtime/model",
    tag = "admin",
    responses(
        (status = 200, description = "Unloaded (or already idle) — runtime snapshot", body = crate::openapi::schemas::RuntimeResponse),
        (status = 409, body = crate::error::ErrorBody, description = "A load/unload is already in progress, generation is still active past the drain timeout, or this server's topology does not support dynamic lifecycle"),
    ),
)]
pub async fn handle_unload_model(
    State(state): State<Arc<AppState>>,
) -> Result<Json<serde_json::Value>, ServerError> {
    state.bump_requests();
    let task_state = Arc::clone(&state);
    run_to_end(&state, async move {
        unload_model(&task_state, UNLOAD_DRAIN_TIMEOUT).await
    })
    .await
}

/// Run a transition in a task of its own. A client that disconnects drops the
/// handler; a transition dropped with it would leave the state at `Loading` or
/// `Unloading`, and an unloading model out of the set, with nothing left to
/// finish either.
async fn run_to_end(
    state: &AppState,
    transition: impl std::future::Future<Output = Result<Json<serde_json::Value>, ServerError>>
        + Send
        + 'static,
) -> Result<Json<serde_json::Value>, ServerError> {
    match tokio::spawn(transition).await {
        Ok(outcome) => outcome,
        Err(e) => {
            // It panicked part-way, so nothing it was moving is bound.
            let mut lifecycle = state.lifecycle.lock().unwrap_or_else(|p| p.into_inner());
            if !matches!(*lifecycle, LifecycleState::Ready { .. }) {
                *lifecycle = LifecycleState::Idle;
            }
            Err(ServerError::Internal(format!(
                "the model transition failed: {e}"
            )))
        }
    }
}

/// The actual `POST` logic, under `policy`: the boot flags and the sources
/// this server may load.
async fn load_model(
    state: &AppState,
    req: LoadModelRequest,
    policy: RuntimeLoadPolicy,
) -> Result<Json<serde_json::Value>, ServerError> {
    state
        .validate_lifecycle_mutation(1)
        .map_err(|e| ServerError::Conflict(e.to_string()))?;

    policy
        .sources
        .check(&req.path)
        .map_err(ServerError::Refused)?;

    let requested_path = PathBuf::from(&req.path);
    {
        let mut lifecycle = state.lifecycle.lock().unwrap_or_else(|p| p.into_inner());
        match crate::state::decide_load(&lifecycle, &requested_path) {
            LoadDecision::Refuse(msg) => return Err(ServerError::Conflict(msg)),
            LoadDecision::AlreadyBound => {
                let current = state.served(None);
                let same_backend = match current {
                    Some(ServedModel::V3(ref model)) => model.backend == req.backend,
                    _ => req.backend == crate::vindex3::V3Backend::Cpu,
                };
                if !same_backend {
                    return Err(ServerError::Conflict("model is already bound with a different backend; unload it before changing backend".into()));
                }
                return Ok(Json(runtime_snapshot(state)));
            }
            LoadDecision::Proceed => *lifecycle = LifecycleState::Loading,
        }
    }

    let load_path = req.path.clone();
    let load_result =
        crate::work::spawn_blocking(move || policy.load(&load_path, req.backend)).await;

    match load_result {
        Ok(Ok(LoadedArtifact::V2(m))) => {
            let model_id = m.id.clone();
            let path = m.path.clone();
            state
                .model_set
                .write()
                .unwrap_or_else(|p| p.into_inner())
                .insert_v2(Arc::new(*m));
            *state.lifecycle.lock().unwrap_or_else(|p| p.into_inner()) =
                LifecycleState::Ready { model_id, path };
            Ok(Json(runtime_snapshot(state)))
        }
        Ok(Ok(LoadedArtifact::V3(m))) => {
            let model_id = m.id.clone();
            let path = m.path.clone();
            state
                .model_set
                .write()
                .unwrap_or_else(|p| p.into_inner())
                .insert_v3(Arc::new(*m));
            *state.lifecycle.lock().unwrap_or_else(|p| p.into_inner()) =
                LifecycleState::Ready { model_id, path };
            Ok(Json(runtime_snapshot(state)))
        }
        Ok(Err(e)) => {
            // Fail closed: nothing was ever bound, so back to idle.
            *state.lifecycle.lock().unwrap_or_else(|p| p.into_inner()) = LifecycleState::Idle;
            Err(ServerError::BadRequest(format!(
                "'{}' did not produce a loadable model: {e}",
                req.path
            )))
        }
        // `run_to_end` turns a panic into an idle server and an error.
        Err(join_err) => std::panic::resume_unwind(join_err.into_panic()),
    }
}

/// The actual `DELETE` logic, with the drain timeout as a parameter so
/// tests aren't bound by [`UNLOAD_DRAIN_TIMEOUT`]'s real duration.
async fn unload_model(
    state: &AppState,
    drain_timeout: Duration,
) -> Result<Json<serde_json::Value>, ServerError> {
    state
        .validate_lifecycle_mutation(0)
        .map_err(|e| ServerError::Conflict(e.to_string()))?;

    let model_id = {
        let mut lifecycle = state.lifecycle.lock().unwrap_or_else(|p| p.into_inner());
        match crate::state::decide_unload(&lifecycle) {
            UnloadDecision::Refuse(msg) => return Err(ServerError::Conflict(msg)),
            UnloadDecision::AlreadyIdle => return Ok(Json(runtime_snapshot(state))),
            UnloadDecision::Proceed { model_id } => {
                *lifecycle = LifecycleState::Unloading {
                    model_id: model_id.clone(),
                };
                model_id
            }
        }
    };

    // Step 1: mark unavailable for new generations by taking it out of
    // the set request resolution reads. An existing in-flight request
    // already cloned its own Arc and keeps working regardless.
    let removed = state
        .model_set
        .write()
        .unwrap_or_else(|p| p.into_inner())
        .remove(&model_id);
    let Some(removed) = removed else {
        // Unreachable in practice — `decide_unload` only proposed this
        // id because `lifecycle` said it was bound — but fail closed
        // rather than panic if the two ever disagree.
        *state.lifecycle.lock().unwrap_or_else(|p| p.into_inner()) = LifecycleState::Idle;
        return Err(ServerError::Internal(format!(
            "model '{model_id}' was marked bound but was not found in the model set"
        )));
    };

    // Step 2: wait for in-flight requests to finish.
    if !drain(&removed, drain_timeout).await {
        // Fail closed: put it back exactly where it came from, report
        // it as still bound, and refuse.
        let path = path_of(&removed).to_path_buf();
        let model_id_owned = model_id_of(&removed).to_string();
        state
            .model_set
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .reinsert(removed);
        *state.lifecycle.lock().unwrap_or_else(|p| p.into_inner()) = LifecycleState::Ready {
            model_id: model_id_owned,
            path,
        };
        return Err(ServerError::Conflict(format!(
            "generation on model '{model_id}' was still active after {}s; the model remains bound",
            drain_timeout.as_secs(),
        )));
    }

    // Step 3: invalidate session/KV state tied to this model identity
    // — every successful unload, not only a reload.
    state.sessions.drop_sessions_bound_to(&model_id).await;
    state.v3_kv.drop_owned_by_model(&model_id);
    state.describe_cache.invalidate();

    // Step 4: report idle.
    *state.lifecycle.lock().unwrap_or_else(|p| p.into_inner()) = LifecycleState::Idle;
    Ok(Json(runtime_snapshot(state)))
}

#[cfg(test)]
mod tests;
