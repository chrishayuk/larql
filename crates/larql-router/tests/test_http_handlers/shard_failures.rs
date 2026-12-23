//! A shard that fails, answers short, or answers for the wrong model must
//! surface as an error, never as a 200 with layers missing.

use super::*;
use larql_router::grid::{GridState, ServerEntry};

const WALK: &str = "/v1/walk-ffn";

/// A shard whose walk-ffn always answers `status` with `body`.
async fn spawn_shard_answering(status: StatusCode, body: Value) -> SocketAddr {
    let app = axum::Router::new().route(
        WALK,
        post(move || {
            let body = body.clone();
            async move { (status, Json(body)) }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    addr
}

async fn post_walk(app: axum::Router, body: Value) -> (StatusCode, Value) {
    let resp = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(WALK)
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), 64 * 1024)
        .await
        .unwrap();
    (status, serde_json::from_slice(&bytes).unwrap())
}

fn entry(id: &str, url: String, model: &str, layers: (u32, u32)) -> ServerEntry {
    ServerEntry {
        server_id: id.into(),
        listen_url: url,
        model_id: model.into(),
        layer_start: layers.0,
        layer_end: layers.1,
        vindex_hash: "h".into(),
        shard_sha256: String::new(),
        cpu_pct: 0.0,
        ram_used: 0,
        requests_in_flight: 0,
        last_seen: std::time::Instant::now(),
        layer_latencies: std::collections::HashMap::new(),
        req_per_sec: 0.0,
        rtt_ms: None,
        expert_start: 0,
        expert_end: 0,
        serves_openai: false,
    }
}

fn grid_router(
    grid: GridState,
    hedge_after: Option<Duration>,
    metrics: Option<Arc<larql_router::metrics::RouterMetrics>>,
) -> axum::Router {
    build_router(Arc::new(AppState {
        static_shards: Vec::new(),
        grid: Some(Arc::new(parking_lot::RwLock::new(grid))),
        client: larql_router::cli_helpers::build_shard_client(5, None).unwrap(),
        metrics,
        #[cfg(feature = "http3")]
        h3_client: None,
        hedge_after,
        openai_responses: Default::default(),
    }))
}

#[tokio::test]
async fn a_failed_shard_fails_the_fan_out_with_its_own_status() {
    let (good, _) = spawn_fake_shard().await;
    for (status, expected) in [
        (StatusCode::BAD_REQUEST, StatusCode::BAD_REQUEST),
        (
            StatusCode::SERVICE_UNAVAILABLE,
            StatusCode::SERVICE_UNAVAILABLE,
        ),
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            StatusCode::INTERNAL_SERVER_ERROR,
        ),
        // The shard refused the router, not the client.
        (StatusCode::UNAUTHORIZED, StatusCode::BAD_GATEWAY),
    ] {
        let bad = spawn_shard_answering(status, json!({"error": "shard says no"})).await;
        let app = make_router(&format!("0-3=http://{good},4-7=http://{bad}"));
        let (got, body) = post_walk(app, json!({"layers": [1, 5]})).await;
        assert_eq!(got, expected, "{body}");
        assert!(body["error"].is_string(), "{body}");
        assert!(body.get("results").is_none(), "{body}");
    }
}

#[tokio::test]
async fn a_shard_that_answers_fewer_layers_is_a_bad_gateway() {
    let (good, _) = spawn_fake_shard().await;
    let short = spawn_shard_answering(StatusCode::OK, json!({"results": [{"layer": 5}]})).await;
    let app = make_router(&format!("0-3=http://{good},4-7=http://{short}"));
    let (status, body) = post_walk(app, json!({"layers": [1, 5, 6]})).await;
    assert_eq!(status, StatusCode::BAD_GATEWAY, "{body}");
    assert!(body["error"].as_str().unwrap().contains("[5]"), "{body}");
}

#[tokio::test]
async fn a_proxied_shard_error_is_not_counted_as_a_success() {
    let bad = spawn_shard_answering(StatusCode::BAD_REQUEST, json!({"error": "no"})).await;
    let mut grid = GridState::default();
    grid.register(entry("a", format!("http://{bad}"), "m", (0, 3)));
    let metrics = larql_router::metrics::RouterMetrics::new();
    let app = grid_router(grid, None, Some(metrics.clone()));
    let (status, _) = post_walk(app, json!({"layer": 1})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let count = |label| {
        metrics
            .walk_ffn_requests_total
            .with_label_values(&[label])
            .get()
    };
    assert_eq!(count("error_4xx"), 1);
    assert_eq!(count("success"), 0);
}

/// A hedge whose secondary fails quickly must not beat a primary that is
/// slow but right.
#[tokio::test]
async fn a_failed_hedge_waits_for_the_primary() {
    let (slow, _) = spawn_slow_shard(Duration::from_millis(300)).await;
    let bad = spawn_shard_answering(StatusCode::BAD_REQUEST, json!({"error": "no"})).await;
    let (other, _) = spawn_fake_shard().await;
    let mut grid = GridState::default();
    grid.register(entry("slow", format!("http://{slow}"), "m", (0, 1)));
    let mut busy = entry("bad", format!("http://{bad}"), "m", (0, 1));
    busy.requests_in_flight = 9;
    grid.register(busy);
    grid.register(entry("other", format!("http://{other}"), "m", (2, 2)));
    let app = grid_router(grid, Some(Duration::from_millis(20)), None);
    let (status, body) = post_walk(app, json!({"layers": [0, 1, 2]})).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["results"].as_array().unwrap().len(), 3);
}

#[tokio::test]
async fn a_primary_that_fails_after_the_hedge_fired_yields_to_the_secondary() {
    let slow_failure = axum::Router::new().route(
        WALK,
        post(|| async {
            tokio::time::sleep(Duration::from_millis(100)).await;
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": "x"})),
            )
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let failing = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, slow_failure).await.unwrap() });
    let (slower, _) = spawn_slow_shard(Duration::from_millis(300)).await;

    let (result, outcome) = larql_router::dispatch::hedged_post_json(
        &reqwest::Client::new(),
        &format!("http://{failing}"),
        Some(&format!("http://{slower}")),
        Some(Duration::from_millis(20)),
        WALK,
        &json!({"layer": 4}),
    )
    .await;
    assert_eq!(result.unwrap()["results"][0]["layer"], 4);
    assert!(outcome.fired && outcome.won);
}

#[tokio::test]
async fn a_grid_with_two_models_refuses_a_request_that_names_neither() {
    let (base, base_calls) = spawn_fake_shard().await;
    let (tuned, tuned_calls) = spawn_fake_shard().await;
    let mut grid = GridState::default();
    grid.register(entry("a", format!("http://{base}"), "base", (0, 3)));
    grid.register(entry("b", format!("http://{tuned}"), "tuned", (0, 3)));
    let app = grid_router(grid, None, None);

    let (status, body) = post_walk(app.clone(), json!({"layer": 1})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(body["error"].as_str().unwrap().contains("base, tuned"));
    assert!(base_calls.inner.lock().await.is_empty());
    assert!(tuned_calls.inner.lock().await.is_empty());

    let (status, _) = post_walk(app, json!({"layer": 1, "model_id": "tuned"})).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(tuned_calls.inner.lock().await.len(), 1);
}

#[tokio::test]
async fn moe_sub_requests_carry_the_residual_and_a_shard_refusal_is_reported() {
    let (shard, calls) = spawn_fake_shard().await;
    let mut grid = GridState::default();
    grid.register(entry("a", format!("http://{shard}"), "m", (0, 3)));
    let request = json!({
        "model_id": "m", "layer": 0, "experts": [3, 1],
        "residual": [0.5, -1.5], "seq_len": 1, "full_output": true,
    });
    let (status, body) = post_walk(grid_router(grid, None, None), request.clone()).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(
        calls.inner.lock().await[0],
        json!({
            "model_id": "m", "layer_experts": [{"layer": 0, "experts": [1, 3]}],
            "residual": [0.5, -1.5], "seq_len": 1, "full_output": true,
        })
    );

    let refusing =
        spawn_shard_answering(StatusCode::BAD_REQUEST, json!({"error": "not here"})).await;
    let mut grid = GridState::default();
    grid.register(entry("a", format!("http://{refusing}"), "m", (0, 3)));
    let (status, body) = post_walk(grid_router(grid, None, None), request).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(
        body["error"].as_str().unwrap().contains("not here"),
        "{body}"
    );
}
