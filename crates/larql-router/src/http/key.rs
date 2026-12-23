//! Optional bearer key on the router's HTTP port (`--http-key`).

use std::sync::Arc;

use axum::extract::{Request, State};
use axum::http::{header, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use larql_router_protocol::bearer::bearer_matches;

use super::{HEALTH_PATH, METRICS_PATH};

/// Refuse a request that does not carry the HTTP key. Health and metrics
/// stay open, as they are for a keyless router.
///
/// A key that matched is removed before the request goes further: it is the
/// router's own credential, and the OpenAI proxy forwards what remains to a
/// grid member's announced URL.
pub(super) async fn require_http_key(
    State(key): State<Arc<str>>,
    mut request: Request,
    next: Next,
) -> Response {
    if [HEALTH_PATH, METRICS_PATH].contains(&request.uri().path()) {
        return next.run(request).await;
    }
    let presented = request
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok());
    if !bearer_matches(presented, &key) {
        return (
            StatusCode::UNAUTHORIZED,
            axum::Json(serde_json::json!({"error": "missing or invalid router HTTP key"})),
        )
            .into_response();
    }
    request.headers_mut().remove(header::AUTHORIZATION);
    next.run(request).await
}
