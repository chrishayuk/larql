//! Which web pages may use this server from a browser (`--cors-origin`).
//!
//! CORS covers ordinary requests. Browsers do not apply it to WebSocket
//! upgrades: any page may open one, and the server is the one that has to look
//! at `Origin`.

use axum::extract::{Request, State};
use axum::http::{header, HeaderMap, HeaderValue};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};

use crate::error::ServerError;

/// The origins named on the command line.
#[derive(Clone, Debug)]
pub struct AllowedOrigins(std::sync::Arc<Vec<HeaderValue>>);

impl AllowedOrigins {
    /// `None` when none are named, which leaves origins unchecked.
    pub fn parse(origins: &[String]) -> Result<Option<Self>, String> {
        if origins.is_empty() {
            return Ok(None);
        }
        origins
            .iter()
            .map(|origin| {
                let bare = origin.trim_end_matches('/');
                let host = bare
                    .split_once("://")
                    .map(|(_, host)| host)
                    .filter(|host| !host.is_empty() && !host.contains('/'));
                host.and_then(|_| HeaderValue::from_str(bare).ok())
                    .ok_or_else(|| {
                        format!(
                            "--cors-origin '{origin}' is not an origin: give scheme and host, \
                             e.g. https://app.example.com"
                        )
                    })
            })
            .collect::<Result<Vec<_>, _>>()
            .map(|origins| Some(Self(std::sync::Arc::new(origins))))
    }

    pub fn list(&self) -> Vec<HeaderValue> {
        self.0.as_ref().clone()
    }

    /// Whether a request may proceed: it names no origin (not a browser), a
    /// listed one, or this server's own host.
    fn admits(&self, headers: &HeaderMap) -> bool {
        let Some(origin) = headers.get(header::ORIGIN) else {
            return true;
        };
        let own_host = || {
            let origin_host = origin.to_str().ok()?.split_once("://")?.1;
            let host = headers.get(header::HOST)?.to_str().ok()?;
            Some(origin_host == host)
        };
        self.0.contains(origin) || own_host().unwrap_or(false)
    }
}

/// Refuses a WebSocket upgrade from a page that is not allowed.
pub async fn check_websocket_origin(
    State(allowed): State<AllowedOrigins>,
    request: Request,
    next: Next,
) -> Response {
    let headers = request.headers();
    if headers.contains_key(header::SEC_WEBSOCKET_KEY) && !allowed.admits(headers) {
        return ServerError::Refused(
            "this origin may not open a WebSocket here; the server allows the origins named \
             with --cors-origin"
                .into(),
        )
        .into_response();
    }
    next.run(request).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::StatusCode;
    use axum::routing::get;
    use tower::ServiceExt as _;

    async fn upgrade_status(origin: Option<&str>) -> StatusCode {
        let allowed = AllowedOrigins::parse(&["https://app.example.com/".to_string()])
            .expect("an origin")
            .expect("one is named");
        let app = axum::Router::new()
            .route("/ws", get(|| async { "reached" }))
            .layer(axum::middleware::from_fn_with_state(
                allowed,
                check_websocket_origin,
            ));
        let mut request = Request::builder()
            .uri("/ws")
            .header(header::HOST, "models.example.com:8080")
            .header(header::SEC_WEBSOCKET_KEY, "key");
        if let Some(origin) = origin {
            request = request.header(header::ORIGIN, origin);
        }
        app.oneshot(request.body(Body::empty()).expect("request"))
            .await
            .expect("infallible")
            .status()
    }

    #[tokio::test]
    async fn only_listed_and_own_origins_may_upgrade() {
        assert_eq!(upgrade_status(None).await, StatusCode::OK);
        for allowed in ["https://app.example.com", "http://models.example.com:8080"] {
            assert_eq!(upgrade_status(Some(allowed)).await, StatusCode::OK);
        }
        for refused in ["https://evil.example", "null"] {
            assert_eq!(
                upgrade_status(Some(refused)).await,
                StatusCode::FORBIDDEN,
                "{refused}"
            );
        }
    }

    #[test]
    fn a_value_that_is_not_an_origin_is_refused() {
        for bad in ["app.example.com", "https://", "https://a.example/path"] {
            assert!(AllowedOrigins::parse(&[bad.to_string()]).is_err(), "{bad}");
        }
        assert!(AllowedOrigins::parse(&[]).expect("none").is_none());
        let one = AllowedOrigins::parse(&["https://a.example/".to_string()])
            .expect("an origin")
            .expect("one is named");
        assert_eq!(one.list(), ["https://a.example"]);
    }
}
