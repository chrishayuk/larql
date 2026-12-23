//! V3 completions over the API, and container loading/refusals.

use super::*;

#[tokio::test]
async fn v3_stream_over_the_api_matches_the_direct_runtime_token_for_token() {
    let container = v3_container();
    let expected = direct_arm(container.path(), NEW_TOKENS);
    assert_eq!(expected.len(), NEW_TOKENS, "fixture must fill the budget");

    let state = v3_state(container.path());
    assert!(
        state.models_snapshot().models.is_empty(),
        "no V2 model may exist while V3 serves"
    );
    let app = larql_server::routes::single_model_router(state);
    let resp = common::post_json(
        app,
        "/v1/completions",
        serde_json::json!({
            "prompt": PROMPT,
            "max_tokens": NEW_TOKENS,
            "stream": true,
        }),
    )
    .await;
    assert_eq!(resp.status(), axum::http::StatusCode::OK);
    let content_type = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_string();
    assert!(content_type.contains("event-stream"), "{content_type}");

    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let body = String::from_utf8(bytes.to_vec()).unwrap();
    assert!(body.contains("[DONE]"));

    let chunks = sse_chunks(&body);
    // One chunk per token plus the final finish_reason chunk.
    assert_eq!(chunks.len(), NEW_TOKENS + 1, "chunk count");
    for (chunk, (_, text)) in chunks[..NEW_TOKENS].iter().zip(&expected) {
        assert_eq!(chunk["choices"][0]["text"], text.as_str());
        assert_eq!(
            chunk["choices"][0]["finish_reason"],
            serde_json::Value::Null
        );
        assert_eq!(chunk["object"], "text_completion");
    }
    // Same first token, same ordering (asserted above), same EOS
    // behaviour: the greedy run never hits a stop, so "length".
    assert_eq!(chunks[NEW_TOKENS]["choices"][0]["finish_reason"], "length");
}

#[tokio::test]
async fn v3_buffered_response_matches_the_direct_runtime() {
    let container = v3_container();
    let expected = direct_arm(container.path(), NEW_TOKENS);
    let expected_text: String = expected.iter().map(|(_, t)| t.as_str()).collect();

    let app = larql_server::routes::single_model_router(v3_state(container.path()));
    let resp = common::post_json(
        app,
        "/v1/completions",
        serde_json::json!({"prompt": PROMPT, "max_tokens": NEW_TOKENS}),
    )
    .await;
    assert_eq!(resp.status(), axum::http::StatusCode::OK);
    let json = common::body_json(resp.into_body()).await;
    assert_eq!(json["choices"][0]["text"], expected_text.as_str());
    assert_eq!(json["choices"][0]["finish_reason"], "length");
    assert_eq!(json["usage"]["prompt_tokens"], 1);
    assert_eq!(json["usage"]["completion_tokens"], NEW_TOKENS);
    assert_eq!(json["object"], "text_completion");
}

#[tokio::test]
async fn v3_stream_honours_client_stop_strings() {
    let container = v3_container();
    let expected = direct_arm(container.path(), NEW_TOKENS);
    // Stop on the third token's surface text: the two tokens before it
    // stream, then the final chunk closes with "stop". The stop string
    // itself is not part of the answer.
    let stop = expected[2].1.clone();
    assert!(!stop.trim().is_empty(), "stop token must have surface text");

    let app = larql_server::routes::single_model_router(v3_state(container.path()));
    let resp = common::post_json(
        app,
        "/v1/completions",
        serde_json::json!({
            "prompt": PROMPT,
            "max_tokens": NEW_TOKENS,
            "stream": true,
            "stop": stop,
        }),
    )
    .await;
    assert_eq!(resp.status(), axum::http::StatusCode::OK);
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let body = String::from_utf8(bytes.to_vec()).unwrap();
    let chunks = sse_chunks(&body);
    assert_eq!(chunks.len(), 2 + 1, "stream must stop at the match");
    assert_eq!(chunks[2]["choices"][0]["finish_reason"], "stop");
    assert!(chunks
        .iter()
        .all(|c| c["choices"][0]["text"] != expected[2].1.as_str()));
}

/// The negative control: the container this server is happily serving
/// CANNOT be opened by the V2 path at all — so V3 serving is provably
/// not "reconstitute an old model, run old inference" in disguise.
#[test]
fn the_served_container_cannot_take_the_v2_path() {
    let container = v3_container();

    let config = load_vindex_config(container.path());
    assert!(
        config.is_err(),
        "V2 config loader must refuse a V3 container"
    );

    let v2_load = load_single_vindex(
        &container.path().to_string_lossy(),
        LoadVindexOptions::default(),
    );
    assert!(
        v2_load.is_err(),
        "V2 model loader must refuse a V3 container"
    );

    let artifact = load_artifact(
        &container.path().to_string_lossy(),
        LoadVindexOptions::default(),
    )
    .unwrap();
    assert!(
        matches!(artifact, LoadedArtifact::V3(_)),
        "binding must resolve to the V3 runtime"
    );
}

#[tokio::test]
async fn v3_model_appears_in_the_models_listing() {
    let container = v3_container();
    let app = larql_server::routes::single_model_router(v3_state(container.path()));
    let resp = common::get(app, "/v1/models").await;
    assert_eq!(resp.status(), axum::http::StatusCode::OK);
    let json = common::body_json(resp.into_body()).await;
    assert_eq!(json["object"], "list");
    let data = json["data"].as_array().unwrap();
    assert_eq!(data.len(), 1);
    assert_eq!(data[0]["object"], "model");
    assert_eq!(data[0]["generation"], 3);
    assert_eq!(data[0]["loaded"], true);
    assert!(data[0]["id"].as_str().is_some_and(|s| !s.is_empty()));
}

#[tokio::test]
async fn v3_buffered_supports_echo_and_batched_prompts() {
    let container = v3_container();
    let app = larql_server::routes::single_model_router(v3_state(container.path()));
    let resp = common::post_json(
        app,
        "/v1/completions",
        serde_json::json!({
            "prompt": ["[3]", "[5]"],
            "max_tokens": 2,
            "echo": true,
        }),
    )
    .await;
    assert_eq!(resp.status(), axum::http::StatusCode::OK);
    let json = common::body_json(resp.into_body()).await;
    let choices = json["choices"].as_array().unwrap();
    assert_eq!(choices.len(), 2);
    assert!(choices[0]["text"].as_str().unwrap().starts_with("[3]"));
    assert!(choices[1]["text"].as_str().unwrap().starts_with("[5]"));
    assert_eq!(json["usage"]["prompt_tokens"], 2);
    assert_eq!(json["usage"]["completion_tokens"], 4);
}

#[tokio::test]
async fn v3_buffered_trims_at_client_stop_strings() {
    let container = v3_container();
    let expected = direct_arm(container.path(), NEW_TOKENS);
    let stop = expected[2].1.clone();

    let app = larql_server::routes::single_model_router(v3_state(container.path()));
    let resp = common::post_json(
        app,
        "/v1/completions",
        serde_json::json!({
            "prompt": PROMPT,
            "max_tokens": NEW_TOKENS,
            "stop": stop,
        }),
    )
    .await;
    assert_eq!(resp.status(), axum::http::StatusCode::OK);
    let json = common::body_json(resp.into_body()).await;
    assert_eq!(json["choices"][0]["finish_reason"], "stop");
    let text = json["choices"][0]["text"].as_str().unwrap();
    let full: String = expected.iter().map(|(_, t)| t.as_str()).collect();
    assert!(text.len() < full.len(), "stop must trim the completion");
}

#[tokio::test]
async fn v3_stream_reports_an_untokenizable_prompt_as_an_error_chunk() {
    let container = v3_container();
    let app = larql_server::routes::single_model_router(v3_state(container.path()));
    // An empty prompt string passes the handler's list-level check but
    // tokenises to zero ids — the in-stream failure path.
    let resp = common::post_json(
        app,
        "/v1/completions",
        serde_json::json!({
            "prompt": "",
            "max_tokens": 4,
            "stream": true,
        }),
    )
    .await;
    // Headers are already SSE by the time tokenisation runs, so the
    // failure arrives as an in-stream error chunk, mirroring V2.
    assert_eq!(resp.status(), axum::http::StatusCode::OK);
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let body = String::from_utf8(bytes.to_vec()).unwrap();
    assert!(body.contains("error"), "{body}");
    assert!(body.contains("[DONE]"));
}

/// Binding refuses a directory that is not a V3 container, naming the
/// open step — never a panic, never a half-bound model.
#[test]
fn load_v3_model_refuses_a_non_container_directory() {
    let empty = tempfile::tempdir().unwrap();
    let err = larql_server::vindex3::load_v3_model(empty.path())
        .err()
        .expect("an empty directory must not bind");
    assert!(err.to_string().contains("open VINDEX3 container"), "{err}");
}

/// A valid container without `tokenizer.json` cannot serve the
/// text-facing API; the refusal names the missing capability.
#[test]
fn load_v3_model_refuses_a_tokenizerless_container() {
    let checkpoint = tempfile::tempdir().unwrap();
    let container = tempfile::tempdir().unwrap();
    encode_fixture_container(
        miniature_glimmer,
        checkpoint.path(),
        container.path(),
        "serve-fixture",
    );
    let err = larql_server::vindex3::load_v3_model(container.path())
        .err()
        .expect("a tokenizerless container must not bind for serving");
    assert!(err.to_string().contains("tokenizer.json"), "{err}");
}

/// A container encoded nameless falls back to the directory name —
/// the last-resort identity, never an empty id.
#[test]
fn a_nameless_container_takes_its_id_from_the_directory() {
    let checkpoint = tempfile::tempdir().unwrap();
    let container = tempfile::tempdir().unwrap();
    encode_fixture_container(miniature_glimmer, checkpoint.path(), container.path(), "");
    std::fs::write(
        container.path().join("tokenizer.json"),
        synthetic_tokenizer_json(G_VOCAB),
    )
    .unwrap();
    let model = larql_server::vindex3::load_v3_model(container.path()).unwrap();
    let dir_name = container
        .path()
        .file_name()
        .unwrap()
        .to_string_lossy()
        .into_owned();
    assert_eq!(model.id, dir_name);
}

/// A prefill failure surfaces as a server error naming the stage, not
/// a panic — driven through the same `generate_v3` the routes use.
#[test]
fn generate_v3_reports_a_prefill_failure_as_a_server_error() {
    let container = v3_container();
    let model = larql_server::vindex3::load_v3_model(container.path()).unwrap();
    let result = larql_server::vindex3::generate_v3(
        &model,
        &[],
        4,
        SamplingConfig::greedy(),
        &EosConfig::builtin(),
        |_, _| {},
    );
    match result {
        Err(e) => assert!(e.to_string().contains("prefill"), "{e}"),
        // If the runtime ever learns to prefill zero tokens this arm
        // keeps the gate honest instead of silently passing.
        Ok(generation) => panic!("empty prefill unexpectedly succeeded: {:?}", generation.ids),
    }
}

/// …and the other arm of the same binding decision: an ordinary V2
/// vindex must resolve to the V2 runtime through the identical
/// `load_artifact` call, so the dispatch is proven in both directions.
#[test]
fn a_v2_vindex_binds_as_v2_through_the_same_artifact_loader() {
    let fixture = common::synthetic_vindex::build();
    let artifact =
        load_artifact(&fixture.dir.to_string_lossy(), LoadVindexOptions::default()).unwrap();
    assert!(
        matches!(artifact, LoadedArtifact::V2(_)),
        "a V2 vindex must bind as V2"
    );
}

/// `/v1/stats` must answer on a V3-only server.
///
/// It used to 404: the handler resolved V2 only, so the `server` block
/// — the sole surface carrying the N1 continuation counters — was
/// unreachable on exactly the deployments N1 runs on. Found by serving
/// a real container, not by a fixture.
#[tokio::test]
async fn stats_answers_on_a_v3_only_server_and_carries_the_server_block() {
    let container = v3_container();
    let app = larql_server::routes::single_model_router(v3_state(container.path()));
    let resp = app
        .oneshot(
            Request::builder()
                .method("GET")
                .uri("/v1/stats")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(
        resp.status(),
        StatusCode::OK,
        "V3-only /v1/stats must not 404"
    );
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();

    // The program's own shape, read from the opened plan.
    assert_eq!(json["generation"], 3);
    assert_eq!(json["component"], "target");
    assert!(json["layers"].as_u64().expect("layers") > 0);
    assert!(json["has_output_head"].as_bool().expect("head"));
    // The V2 vocabulary must not be faked onto a V3 binding.
    assert!(json.get("features").is_none());
    assert!(json.get("extract_level").is_none());

    // The reason this endpoint matters on V3 at all.
    let kv = &json["server"]["v3_kv"];
    assert!(kv["enabled"].as_bool().expect("enabled"));
    for counter in ["hits", "misses", "resumptions", "reused_tokens_total"] {
        assert!(kv[counter].is_number(), "missing v3_kv.{counter}");
    }
    assert!(json["server"]["sessions"]["active"].is_number());
}

/// Service modes without a V3 implementation must refuse rather than
/// silently accept flags such as `--no-infer`. CPU layer slicing is
/// tested separately through its actual HTTP contract.
#[test]
fn a_v3_container_refuses_options_it_cannot_honour() {
    let container = v3_container();
    let path = container.path().to_string_lossy().to_string();

    for (label, opts) in [
        (
            "--no-infer",
            LoadVindexOptions {
                no_infer: true,
                ..LoadVindexOptions::default()
            },
        ),
        (
            "--embed-only",
            LoadVindexOptions {
                embed_only: true,
                ..LoadVindexOptions::default()
            },
        ),
    ] {
        let msg = match load_artifact(&path, opts) {
            Err(e) => e.to_string(),
            Ok(_) => panic!("{label} must be refused, not silently ignored"),
        };
        assert!(
            msg.contains("do not support") && msg.contains(label),
            "{label}: refusal must name the option — got {msg}"
        );
    }

    // And the same container binds cleanly with no such options.
    let ok = load_artifact(&path, LoadVindexOptions::default())
        .map_err(|e| e.to_string())
        .expect("a V3 container with no unsupported options binds");
    assert!(matches!(ok, LoadedArtifact::V3(_)));
}

/// `V3Model::requests_in_flight` must reflect generation genuinely
/// running, not just "a request handler is somewhere on the stack" —
/// the guard lives inside `generate_v3_request` for exactly this
/// reason (see `docs/runtime-lifecycle-design.md` and the doc comment
/// on `V3GenerationGuard`). A before/after check alone can't catch an
/// incorrectly scoped guard (e.g. one that decrements immediately
/// after entering, or one entered too late to cover the decode loop):
/// this test needs to observe `1` *while* a real generation is
/// mid-flight on another thread, then `0` once it's done.
#[test]
fn v3_generation_in_flight_counter_reflects_genuine_concurrency() {
    let container = v3_container();
    let artifact = load_artifact(
        &container.path().to_string_lossy(),
        LoadVindexOptions::default(),
    )
    .unwrap();
    let model = match artifact {
        LoadedArtifact::V3(m) => Arc::new(*m),
        LoadedArtifact::V2(_) => panic!("a VINDEX3 container must bind as V3"),
    };
    assert_eq!(model.requests_in_flight(), 0, "idle before any generation");

    let prompt_ids: Vec<u32> = model
        .tokenizer
        .encode(PROMPT, true)
        .unwrap()
        .get_ids()
        .to_vec();
    assert!(!prompt_ids.is_empty());

    let model_bg = Arc::clone(&model);
    let handle = std::thread::spawn(move || {
        generate_v3(
            &model_bg,
            &prompt_ids,
            NEW_TOKENS,
            SamplingConfig::greedy(),
            &EosConfig::builtin(),
            |_id, _text| {
                // Widen the in-flight window enough for the polling
                // loop below to catch it deterministically — the same
                // technique `ensure_weights_cell_single_flights_
                // concurrent_loaders` (state/loaded_model.rs) uses to
                // make a race window observable in a unit test.
                std::thread::sleep(std::time::Duration::from_millis(15));
            },
        )
        .expect("generation must succeed against the fixture container");
    });

    // Poll for genuine in-flight work rather than sleeping a fixed
    // guess-and-hope duration — fail loudly if it's never observed,
    // rather than passing on a lucky timing coincidence.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    let mut observed_in_flight = false;
    while std::time::Instant::now() < deadline {
        if model.requests_in_flight() == 1 {
            observed_in_flight = true;
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    assert!(
        observed_in_flight,
        "never observed requests_in_flight() == 1 while a generation with a 15ms/token \
         callback delay ({} tokens) was running on another thread",
        NEW_TOKENS
    );

    handle.join().expect("generation thread must not panic");
    assert_eq!(
        model.requests_in_flight(),
        0,
        "the guard must decrement back to 0 once generation returns"
    );
}

/// The runtime lifecycle binds and releases a VINDEX3 container as it does a
/// V2 one, and the unload waits for whoever still holds the model.
#[tokio::test]
async fn v3_model_loads_and_unloads_at_run_time() {
    const ROUTE: &str = "/v1/runtime/model";
    let container = v3_container();
    let state = v3_state(container.path());
    state.model_set.write().unwrap().v3_models.clear();
    let app = larql_server::routes::single_model_router(state.clone());

    let load = serde_json::json!({"path": container.path()});
    let resp = common::post_json(app.clone(), ROUTE, load).await;
    assert_eq!(resp.status(), axum::http::StatusCode::OK);

    let held = state.model_set.read().unwrap().v3_models[0].clone();
    let unload = tokio::spawn(common::delete(app, ROUTE));
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    assert!(!unload.is_finished(), "a request still holds the model");
    drop(held);
    let resp = unload.await.unwrap();
    assert_eq!(resp.status(), axum::http::StatusCode::OK);
    assert!(common::body_json(resp.into_body()).await["model"].is_null());
}
