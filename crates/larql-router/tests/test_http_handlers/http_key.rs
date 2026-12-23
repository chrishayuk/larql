//! `--http-key` on the router's HTTP port and `--shard-key` towards shards.

use super::*;
use larql_router::cli_helpers::build_shard_client;
use larql_router::http::build_router_with_key;

const HTTP_KEY: &str = "router-key";
const SHARD_KEY: &str = "shard-key";

type SeenAuth = Arc<Mutex<Vec<Option<String>>>>;

/// A shard that records the `Authorization` it was sent, and one that
/// answers a redirect.
async fn spawn_auth_recorder() -> (SocketAddr, SeenAuth) {
    let seen = SeenAuth::default();
    let recorder = seen.clone();
    let app = axum::Router::new()
        .route(
            "/v1/walk-ffn",
            post(move |headers: axum::http::HeaderMap| {
                let recorder = recorder.clone();
                async move {
                    let auth = headers
                        .get(header::AUTHORIZATION)
                        .map(|v| v.to_str().unwrap().to_string());
                    recorder.lock().await.push(auth);
                    Json(json!({"layer": 0}))
                }
            }),
        )
        .route(
            "/v1/stats",
            get(|| async { axum::response::Redirect::temporary("/elsewhere") }),
        )
        .route("/elsewhere", get(fake_stats));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (addr, seen)
}

fn app(shard: SocketAddr, http_key: Option<&str>, shard_key: Option<&str>) -> axum::Router {
    let state = Arc::new(AppState {
        static_shards: parse_shards(&format!("0-3=http://{shard}")).unwrap(),
        grid: None,
        client: build_shard_client(5, shard_key).unwrap(),
        metrics: None,
        #[cfg(feature = "http3")]
        h3_client: None,
        hedge_after: None,
        openai_responses: Default::default(),
    });
    build_router_with_key(state, http_key)
}

async fn send(app: axum::Router, method: &str, uri: &str, auth: Option<&str>) -> StatusCode {
    let mut request = Request::builder()
        .method(method)
        .uri(uri)
        .header(header::CONTENT_TYPE, "application/json");
    if let Some(key) = auth {
        request = request.header(header::AUTHORIZATION, format!("Bearer {key}"));
    }
    app.oneshot(request.body(Body::from(r#"{"layer":0}"#)).unwrap())
        .await
        .unwrap()
        .status()
}

#[tokio::test]
async fn the_http_key_guards_every_route_but_health_and_metrics() {
    let (shard, seen) = spawn_auth_recorder().await;
    let app = app(shard, Some(HTTP_KEY), Some(SHARD_KEY));
    for wrong in [None, Some("other")] {
        assert_eq!(
            send(app.clone(), "POST", "/v1/walk-ffn", wrong).await,
            StatusCode::UNAUTHORIZED
        );
        assert_eq!(
            send(app.clone(), "GET", "/v1/models", wrong).await,
            StatusCode::UNAUTHORIZED
        );
    }
    assert!(seen.lock().await.is_empty(), "nothing reached the shard");
    assert_eq!(
        send(app.clone(), "GET", "/v1/health", None).await,
        StatusCode::OK
    );
    assert_ne!(
        send(app.clone(), "GET", "/metrics", None).await,
        StatusCode::UNAUTHORIZED
    );

    // The shard sees the shard key, never the router's.
    assert_eq!(
        send(app, "POST", "/v1/walk-ffn", Some(HTTP_KEY)).await,
        StatusCode::OK
    );
    assert_eq!(
        *seen.lock().await,
        vec![Some(format!("Bearer {SHARD_KEY}"))]
    );
}

#[tokio::test]
async fn without_keys_the_port_stays_open_and_sends_no_credential() {
    let (shard, seen) = spawn_auth_recorder().await;
    let app = app(shard, None, None);
    assert_eq!(
        send(app, "POST", "/v1/walk-ffn", None).await,
        StatusCode::OK
    );
    assert_eq!(*seen.lock().await, vec![None]);
}

#[tokio::test]
async fn a_shard_redirect_is_not_followed() {
    let (shard, _) = spawn_auth_recorder().await;
    assert_eq!(
        send(app(shard, None, None), "GET", "/v1/stats", None).await,
        StatusCode::SERVICE_UNAVAILABLE
    );
}
