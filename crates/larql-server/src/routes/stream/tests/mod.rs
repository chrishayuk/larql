use super::*;
use std::collections::HashMap;
use std::sync::atomic::AtomicU64;

use larql_vindex::ndarray::Array2;
use larql_vindex::{
    ExtractLevel, FeatureMeta, LayerBands, PatchedVindex, QuantFormat, VectorIndex, VindexConfig,
    VindexLayerInfo,
};
use tokio::sync::RwLock;

use crate::cache::DescribeCache;
use crate::session::SessionManager;
use crate::state::LoadedModel;

#[test]
fn websocket_error_shape_is_stable() {
    let msg = ws_error("bad input");
    assert_eq!(msg["type"], WS_TYPE_ERROR);
    assert_eq!(msg["message"], "bad input");
}

// The send helpers need a live WebSocket to exercise; they're
// covered transitively by the integration suite (test_http_*),
// which exercises the WS upgrade path. The intent of the refactor
// is purely a deduplication of the
// `socket.send(Message::Text(value.to_string().into())).await`
// pattern that previously appeared at 8 sites.

#[test]
fn websocket_layer_shape_includes_edges() {
    let msg = ws_layer(
        7,
        vec![serde_json::json!({
            "target": "Paris",
            "gate_score": 9.1,
            "feature": 3,
        })],
    );
    assert_eq!(msg["type"], WS_TYPE_LAYER);
    assert_eq!(msg["layer"], 7);
    assert_eq!(msg["edges"][0]["target"], "Paris");
}

#[test]
fn websocket_done_shapes_are_stable() {
    let empty = ws_empty_done();
    assert_eq!(empty["type"], WS_TYPE_DONE);
    assert_eq!(empty["total_edges"], 0);

    let done = ws_done("France", 2, 1.25);
    assert_eq!(done["type"], WS_TYPE_DONE);
    assert_eq!(done["entity"], "France");
    assert_eq!(done["total_edges"], 2);
    assert_eq!(done["latency_ms"], 1.25);
}

#[test]
fn websocket_prediction_rounds_probability() {
    let msg = ws_prediction(2, "Paris", 0.123456);
    assert_eq!(msg["type"], WS_TYPE_PREDICTION);
    assert_eq!(msg["rank"], 2);
    assert_eq!(msg["token"], "Paris");
    assert_eq!(msg["probability"], 0.1235);
}

#[test]
fn websocket_infer_done_shape_is_stable() {
    let msg = ws_infer_done("prompt", "walk", 3, 4.5);
    assert_eq!(msg["type"], WS_TYPE_INFER_DONE);
    assert_eq!(msg["prompt"], "prompt");
    assert_eq!(msg["mode"], "walk");
    assert_eq!(msg["predictions"], 3);
    assert_eq!(msg["latency_ms"], 4.5);
}

fn functional_tokenizer() -> larql_vindex::tokenizers::Tokenizer {
    let json = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"France":0,"Germany":1,"capital":2,"UNK":7},"unk_token":"UNK"}}"#;
    larql_vindex::tokenizers::Tokenizer::from_bytes(json.as_bytes()).unwrap()
}

fn test_model(labels: HashMap<(usize, usize), String>) -> Arc<LoadedModel> {
    let mut gate = Array2::<f32>::zeros((3, 4));
    gate[[0, 0]] = 10.0;
    gate[[1, 1]] = 10.0;
    gate[[2, 2]] = 1.0;
    let meta = vec![
        Some(FeatureMeta {
            top_token: "Paris".into(),
            top_token_id: 10,
            c_score: 0.9,
            top_k: vec![],
        }),
        Some(FeatureMeta {
            top_token: "French".into(),
            top_token_id: 11,
            c_score: 0.8,
            top_k: vec![],
        }),
        Some(FeatureMeta {
            top_token: "x".into(),
            top_token_id: 12,
            c_score: 0.1,
            top_k: vec![],
        }),
    ];
    let mut embeddings = Array2::<f32>::zeros((8, 4));
    embeddings[[0, 0]] = 1.0;
    embeddings[[1, 1]] = 1.0;
    let config = VindexConfig {
        version: 2,
        model: "test/model".into(),
        family: "test".into(),
        source: None,
        checksums: None,
        num_layers: 1,
        hidden_size: 4,
        intermediate_size: 3,
        vocab_size: 8,
        embed_scale: 1.0,
        extract_level: ExtractLevel::Browse,
        dtype: larql_vindex::StorageDtype::default(),
        quant: QuantFormat::None,
        layer_bands: Some(LayerBands {
            syntax: (0, 0),
            knowledge: (0, 0),
            output: (0, 0),
        }),
        layers: vec![VindexLayerInfo {
            layer: 0,
            num_features: 3,
            offset: 0,
            length: 48,
            num_experts: None,
            num_features_per_expert: None,
        }],
        down_top_k: 5,
        has_model_weights: false,
        model_config: None,
        fp4: None,
        ffn_layout: None,
        bitnet_layout: None,
    };
    Arc::new(LoadedModel {
        id: "model".into(),
        path: std::path::PathBuf::from("/nonexistent"),
        config,
        patched: Arc::new(RwLock::new(PatchedVindex::new(VectorIndex::new(
            vec![Some(gate)],
            vec![Some(meta)],
            1,
            4,
        )))),
        embeddings,
        embed_scale: 1.0,
        tokenizer: functional_tokenizer(),
        infer_disabled: true,
        ffn_only: false,
        embed_only: false,
        embed_store: None,
        release_mmap_after_request: false,
        weights: std::sync::OnceLock::new(),
        weights_init: std::sync::Mutex::new(()),
        bitnet_model: std::sync::OnceLock::new(),
        bitnet_init: std::sync::Mutex::new(()),
        probe_labels: labels,
        layer_latency_tracker: std::sync::Arc::new(crate::metrics::LayerLatencyTracker::new()),
        requests_in_flight: std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0)),
        requests_total: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)),
        expert_filter: None,
        unit_filter: None,
        moe_remote: None,
        #[cfg(all(feature = "metal-experts", target_os = "macos"))]
        metal_backend: std::sync::OnceLock::new(),
        #[cfg(all(feature = "metal-experts", target_os = "macos"))]
        moe_scratches: std::sync::Mutex::new(std::collections::HashMap::new()),
        #[cfg(all(feature = "metal-experts", target_os = "macos"))]
        metal_ffn_layer_bufs: std::sync::OnceLock::new(),
    })
}

fn test_state(models: Vec<Arc<LoadedModel>>) -> Arc<AppState> {
    let router_topology = crate::state::RouterTopology::for_boot_count(models.len());
    Arc::new(AppState {
        model_set: std::sync::RwLock::new(crate::state::ModelSet {
            models,
            v3_models: Vec::new(),
            aliases: Default::default(),
        }),
        router_topology,
        lifecycle: std::sync::Mutex::new(crate::state::LifecycleState::Idle),
        started_at: std::time::Instant::now(),
        requests_served: AtomicU64::new(0),
        api_key: None,
        sessions: SessionManager::new(3600),
        describe_cache: DescribeCache::new(0),
        infer_timeout: std::time::Duration::from_secs(60),
        patch_sources: Default::default(),
        responses: crate::response_store::ResponseStore::new(),
        v3_kv: crate::response_kv::ResponseKvCache::new(
            crate::response_kv::DEFAULT_MAX_ENTRIES,
            crate::response_kv::DEFAULT_TTL_SECS,
        ),
        runtime: std::sync::Arc::new(crate::runtime_stats::RuntimeRecorder::new()),
    })
}

#[tokio::test]
async fn stream_describe_messages_reports_missing_entity() {
    let state = test_state(vec![test_model(HashMap::new())]);
    let messages = stream_describe_messages(&state, &serde_json::json!({})).await;
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0]["type"], WS_TYPE_ERROR);
    assert_eq!(messages[0]["message"], "missing entity");
}

#[tokio::test]
async fn stream_describe_messages_reports_no_model() {
    let state = test_state(vec![]);
    let messages = stream_describe_messages(&state, &serde_json::json!({"entity": "France"})).await;
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0]["type"], WS_TYPE_ERROR);
    assert_eq!(messages[0]["message"], "no model loaded");
}

#[tokio::test]
async fn stream_describe_messages_builds_layer_and_done_messages() {
    let mut labels = HashMap::new();
    labels.insert((0, 0), "capital".into());
    let state = test_state(vec![test_model(labels)]);
    let messages = stream_describe_messages(&state, &serde_json::json!({"entity": "France"})).await;

    assert_eq!(messages.len(), 2);
    assert_eq!(messages[0]["type"], WS_TYPE_LAYER);
    assert_eq!(messages[0]["layer"], 0);
    assert_eq!(messages[0]["edges"][0]["target"], "Paris");
    assert_eq!(messages[0]["edges"][0]["relation"], "capital");
    assert_eq!(messages[0]["edges"][0]["source"], PROBE_RELATION_SOURCE);
    assert_eq!(messages[1]["type"], WS_TYPE_DONE);
    assert_eq!(messages[1]["entity"], "France");
    assert_eq!(messages[1]["total_edges"], 1);
}

#[test]
fn an_infer_command_cannot_ask_for_unbounded_rows() {
    assert_eq!(
        requested_rows(&serde_json::json!({})),
        Ok(DEFAULT_INFER_ROWS)
    );
    assert_eq!(requested_rows(&serde_json::json!({"top": 7})), Ok(7));
    for top in [limits::MAX_RESULT_ROWS as u64 + 1, u64::MAX] {
        let refusal = requested_rows(&serde_json::json!({"top": top})).unwrap_err();
        assert!(refusal.contains("top"), "{refusal}");
    }
}

#[test]
fn a_cancelled_reply_says_whether_the_work_ended() {
    let running = ws_cancelled(3, false, 1.0);
    assert_eq!(running["type"], WS_TYPE_DONE);
    assert_eq!(running["cancelled"], true);
    assert_eq!(running["compute_stopped"], false);
    assert_eq!(ws_cancelled(3, true, 1.0)["compute_stopped"], true);
}
