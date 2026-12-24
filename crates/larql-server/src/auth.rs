//! API key authentication middleware.
//!
//! The comparison itself — hashed, constant time — is
//! [`larql_router_protocol::bearer`], shared with the router's listeners.

use std::sync::Arc;

use crate::http::HEALTH_PATH;
use crate::state::AppState;
use axum::extract::State;
use axum::http::{Request, StatusCode};
use axum::middleware::Next;
use axum::response::Response;

pub use larql_router_protocol::bearer::bearer_matches;

/// Middleware that validates the Authorization: Bearer <api_key> header.
/// If no api_key is configured, all requests pass through.
pub async fn auth_middleware(
    State(state): State<Arc<AppState>>,
    request: Request<axum::body::Body>,
    next: Next,
) -> Result<Response, StatusCode> {
    let required_key = match &state.api_key {
        Some(key) => key,
        None => return Ok(next.run(request).await),
    };

    // Allow health checks without auth.
    if request.uri().path() == HEALTH_PATH {
        return Ok(next.run(request).await);
    }

    let auth_header = request
        .headers()
        .get("authorization")
        .and_then(|v| v.to_str().ok());

    if bearer_matches(auth_header, required_key) {
        Ok(next.run(request).await)
    } else {
        Err(StatusCode::UNAUTHORIZED)
    }
}

/// The gRPC twin of [`auth_middleware`]: every call must carry
/// `authorization: Bearer <api_key>` metadata when a key is configured.
/// gRPC has no health route to exempt.
pub fn grpc_interceptor(
    api_key: Option<String>,
) -> impl FnMut(tonic::Request<()>) -> Result<tonic::Request<()>, tonic::Status> + Clone {
    move |request: tonic::Request<()>| {
        let Some(expected) = &api_key else {
            return Ok(request);
        };
        let header = request
            .metadata()
            .get("authorization")
            .and_then(|v| v.to_str().ok());
        if bearer_matches(header, expected) {
            Ok(request)
        } else {
            Err(tonic::Status::unauthenticated("missing or invalid API key"))
        }
    }
}
