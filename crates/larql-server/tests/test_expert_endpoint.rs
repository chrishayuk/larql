//! End-to-end parity test for `POST /v1/expert/batch`.
//!
//! Spins up the real `larql-server` router (same axum app that ships in
//! production) on an OS-assigned port, then drives it through the real
//! `RemoteMoeBackend` from `larql-inference`.  Output is compared
//! bit-for-bit against a local `cpu_moe_forward` call on the same weights.
//!
//! What this proves:
//!   1. `routes::expert` handlers are correctly wired and reachable.
//!   2. JSON wire format serialises/deserialises cleanly end-to-end.
//!   3. `RemoteMoeBackend` routes, dispatches, and accumulates outputs
//!      identically to the local path.
//!   4. Two-shard split gives the same result as a single shard.
//!   5. `reshard()` swaps endpoints live without breaking the next call.
//!   6. Expert owned by a different shard → `NoShard` error.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

use tokio::net::TcpListener;

use larql_compute::cpu::ops::moe::cpu_moe_forward;
use larql_compute::MoeLayerWeights;
use larql_inference::{
    ndarray::ArcArray2, MoeRouterWeights, RemoteMoeBackend, RemoteMoeError, ShardConfig,
};
use larql_models::weights::ModelWeights;
use larql_models::{ModelArchitecture, ModelConfig};
use larql_vindex::{
    ndarray::Array2, ExtractLevel, LayerBands, PatchedVindex, QuantFormat, VectorIndex,
    VindexConfig, VindexLayerInfo,
};

use larql_server::{
    cache::DescribeCache,
    routes::single_model_router,
    session::SessionManager,
    state::{AppState, LoadedModel},
};

// ── Synthetic weight dimensions ───────────────────────────────────────────────

const NUM_EXPERTS: usize = 4;
const TOP_K: usize = 2;
const HIDDEN: usize = 8;
const INTER: usize = 6;
const VOCAB: usize = 8;

// ── Minimal test ModelArchitecture ────────────────────────────────────────────

struct TestMoeArch {
    cfg: ModelConfig,
}

impl TestMoeArch {
    fn new() -> Self {
        Self {
            cfg: ModelConfig {
                model_type: "test-moe".to_string(),
                norm_eps: None,
                num_layers: 1,
                hidden_size: HIDDEN,
                intermediate_size: 16,
                ffn_intermediate_size_by_layer: None,
                head_dim: 4,
                num_q_heads: 2,
                num_kv_heads: 2,
                vocab_size: Some(VOCAB),
                rope_base: 10000.0,
                layer_rope_theta: None,
                rope_local_base: None,
                sliding_window: None,
                use_sliding_window: None,
                position_embedding_type: None,
                no_rope_layers: None,
                no_rope_layer_interval: None,
                rope_interleaved: None,
                use_mrope: None,
                ffn_shape_name: None,
                is_llama_config: None,
                max_window_layers: None,
                num_experts: Some(NUM_EXPERTS),
                num_experts_per_token: None,
                num_shared_experts: None,
                shared_expert_intermediate_size: None,
                hc_streams: None,
                hc_sinkhorn_iters: None,
                hc_eps: None,
                attn_res_block_size: None,
                enable_moe_block: true,
                top_k_experts: Some(TOP_K),
                moe_intermediate_size: Some(INTER),
                swiglu_limit: None,
                norm_topk_prob: None,
                routed_expert_hidden_size: None,
                latent_moe_use_norm: None,
                kv_lora_rank: None,
                q_lora_rank: None,
                qk_nope_head_dim: None,
                qk_rope_head_dim: None,
                v_head_dim: None,
                index_topk: None,
                index_n_heads: None,
                index_head_dim: None,
                rope_scaling: None,
                attn_logit_softcapping: None,
                final_logit_softcapping: None,
                query_pre_attn_scalar: None,
                embedding_multiplier: None,
                residual_multiplier: None,
                attention_multiplier: None,
                logits_scaling: None,
                global_head_dim: None,
                num_global_kv_heads: None,
                partial_rotary_factor: None,
                sliding_window_pattern: None,
                layer_types: None,
                attention_k_eq_v: false,
                per_layer_embed_dim: None,
                num_kv_shared_layers: None,
                has_vision_config: false,
                tie_word_embeddings: None,
                qk_scale_factor: None,
                output_multiplier: None,
                post_norm_eps: None,
                attention_bias: None,
                qkv_bias: None,
                declares_rotary: false,
                use_parallel_residual: None,
                do_layer_norm_before: None,
                remove_final_layer_norm: None,
                word_embed_proj_dim: None,
                rotary_dim: None,
                scale_attn_weights: None,
                scale_attn_by_inverse_layer_idx: None,
                reorder_and_upcast_attn: None,
                add_cross_attention: None,
                mlp_bias: None,
                hidden_act: None,
                activation_situ_beta: None,
                activation_situ_linear_beta: None,
                max_position_embeddings: None,
                image_token_id: None,
                video_token_id: None,
                out_hidden_size: None,
                projector_hidden_size: None,
                projector_hidden_act: None,
                target_layer_ids: None,
                draft_block_size: None,
                mask_token_id: None,
                use_double_wide_mlp: None,
                vocab_size_per_layer_input: None,
                linear_conv_kernel_dim: None,
                linear_key_head_dim: None,
                linear_value_head_dim: None,
                linear_num_key_heads: None,
                linear_num_value_heads: None,
                linear_attn_interleave: larql_models::config::DeclaredInterleave::Absent,
                mtp_interleave: larql_models::config::DeclaredInterleave::Absent,
                kda_geometry: None,
                kda_gate_lower_bound: None,
                kda_safe_gate: None,
                kda_use_full_rank_gate: None,
                mla_use_output_gate: None,
                router_activation: None,
                routed_scaling_factor: None,
                expert_groups: None,
                topk_group: None,
                use_grouped_topk: None,
                moe_layer_freq: None,
                first_k_dense_replace: None,
                mla_use_nope: None,
                model_max_length: None,
                d_rel: None,
                rel_extent: None,
                mamba_ssm_dtype: None,
                mamba2_geometry: None,
                mamba2_provenance: None,
                conv_qkv_attn: None,
                conv_qkv_provenance: None,
                attn_causal: None,
                pad_vocab_size_multiple: None,
                fused_add_norm: None,
                mlp_intermediate_size: None,
                mlp_padding_size: None,
                use_mlp_bias: None,
                residual_in_fp32: None,
                attn_output_gate: None,
                output_gate_type: None,
                mtp_num_hidden_layers: None,
                mtp_use_dedicated_embeddings: None,
                mrope_interleaved: None,
                mrope_section: None,
            },
        }
    }
}

use larql_models::architecture_prelude::*;

impl ArchitectureCore for TestMoeArch {
    fn family(&self) -> &str {
        "test-moe"
    }

    fn config(&self) -> &ModelConfig {
        &self.cfg
    }
}

impl Norms for TestMoeArch {
    fn norm_eps(&self) -> f32 {
        1e-6
    }
}

impl FeedForward for TestMoeArch {
    fn is_hybrid_moe(&self) -> bool {
        true
    }

    fn num_experts(&self) -> usize {
        NUM_EXPERTS
    }

    fn num_experts_per_token(&self) -> usize {
        TOP_K
    }

    fn moe_intermediate_size(&self) -> usize {
        INTER
    }

    fn packed_experts_gate_up_key(&self, _: usize) -> Option<String> {
        Some("test.gate_up".into())
    }

    fn packed_experts_down_key(&self, _: usize) -> Option<String> {
        Some("test.down".into())
    }

    fn moe_router_key(&self, _: usize) -> Option<String> {
        Some("test.router".into())
    }

    fn moe_pre_experts_norm_key(&self, _: usize) -> Option<String> {
        Some("test.pre_norm".into())
    }
}

impl TensorKeys for TestMoeArch {}
impl Position for TestMoeArch {}
impl Attention for TestMoeArch {}
impl LatentAttention for TestMoeArch {}
impl Embeddings for TestMoeArch {}
impl ModelArchitecture for TestMoeArch {}

// ── BF16 packing helper ───────────────────────────────────────────────────────

fn pack_bf16(data: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() * 2);
    for &v in data {
        let bits = v.to_bits();
        let bf16 = (bits >> 16) as u16;
        out.extend_from_slice(&bf16.to_le_bytes());
    }
    out
}

// ── Synthetic weight factories ────────────────────────────────────────────────

fn make_gate_up_bytes() -> Vec<u8> {
    let f32s: Vec<f32> = (0..NUM_EXPERTS * 2 * INTER * HIDDEN)
        .map(|i| (i as f32 * 0.01 - 0.5).clamp(-0.25, 0.25))
        .collect();
    pack_bf16(&f32s)
}

fn make_down_bytes() -> Vec<u8> {
    let f32s: Vec<f32> = (0..NUM_EXPERTS * HIDDEN * INTER)
        .map(|i| (i as f32 * 0.01 - 0.5).clamp(-0.25, 0.25))
        .collect();
    pack_bf16(&f32s)
}

fn make_router_proj() -> Vec<f32> {
    (0..NUM_EXPERTS * HIDDEN)
        .map(|i| (i as f32 + 1.0) * 0.05)
        .collect()
}

fn make_pre_norm() -> Vec<f32> {
    vec![1.0f32; HIDDEN]
}

fn make_input() -> Vec<f32> {
    (0..HIDDEN).map(|i| (i as f32 + 1.0) * 0.1).collect()
}

// ── LoadedModel factory ───────────────────────────────────────────────────────

fn make_loaded_model(
    gate_up: Vec<u8>,
    down: Vec<u8>,
    router_proj: Vec<f32>,
    pre_norm: Vec<f32>,
) -> LoadedModel {
    let gate = Array2::<f32>::zeros((2, HIDDEN));
    let index = VectorIndex::new(vec![Some(gate)], vec![None], 1, HIDDEN);
    let patched = PatchedVindex::new(index);

    let tok_json =
        r#"{"version":"1.0","model":{"type":"BPE","vocab":{},"merges":[]},"added_tokens":[]}"#;
    let tokenizer = larql_vindex::tokenizers::Tokenizer::from_bytes(tok_json).unwrap();

    let config = VindexConfig {
        version: 2,
        model: "test-moe".to_string(),
        family: "test".to_string(),
        source: None,
        checksums: None,
        num_layers: 1,
        hidden_size: HIDDEN,
        intermediate_size: 16,
        vocab_size: VOCAB,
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
            num_features: 2,
            offset: 0,
            length: 32,
            num_experts: None,
            num_features_per_expert: None,
        }],
        down_top_k: 1,
        has_model_weights: false,
        model_config: None,
        fp4: None,
        ffn_layout: None,
        bitnet_layout: None,
    };

    // Build ModelWeights with expert data in raw_bytes (no mmap needed).
    let mut raw_bytes = HashMap::new();
    raw_bytes.insert("test.gate_up".to_string(), gate_up);
    raw_bytes.insert("test.down".to_string(), down);

    let mut vectors = HashMap::new();
    vectors.insert("test.router".to_string(), router_proj);
    vectors.insert("test.pre_norm".to_string(), pre_norm);

    let embed: ArcArray2<f32> = ArcArray2::zeros((VOCAB, HIDDEN));
    let weights = ModelWeights {
        tensors: HashMap::new(),
        vectors,
        raw_bytes,
        packed_mmaps: HashMap::new(),
        skipped_tensors: Vec::new(),
        packed_byte_ranges: HashMap::new(),
        per_layer_ffn_format: Default::default(),
        per_layer_ffn_arrangement: Default::default(),
        embed: embed.clone(),
        lm_head: embed,
        position_embed: None,
        arch: Box::new(TestMoeArch::new()),
        num_layers: 1,
        hidden_size: HIDDEN,
        intermediate_size: 16,
        vocab_size: VOCAB,
        head_dim: 4,
        num_q_heads: 2,
        num_kv_heads: 2,
        rope_base: 10000.0,
    };

    let lock = OnceLock::new();
    lock.set(std::sync::RwLock::new(weights)).ok();

    LoadedModel {
        id: "test-moe".into(),
        path: PathBuf::from("/nonexistent"),
        config,
        patched: std::sync::Arc::new(tokio::sync::RwLock::new(patched)),
        embeddings: Array2::zeros((VOCAB, HIDDEN)),
        embed_scale: 1.0,
        tokenizer,
        infer_disabled: true,
        ffn_only: false,
        embed_only: false,
        embed_store: None,
        release_mmap_after_request: false,
        weights: lock,
        weights_init: std::sync::Mutex::new(()),
        bitnet_model: std::sync::OnceLock::new(),
        bitnet_init: std::sync::Mutex::new(()),
        probe_labels: HashMap::new(),
        layer_latency_tracker: std::sync::Arc::new(
            larql_server::metrics::LayerLatencyTracker::new(),
        ),
        requests_in_flight: std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0)),
        requests_total: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)),
        expert_filter: None,
        unit_filter: None,
        moe_remote: None,
        #[cfg(all(feature = "metal-experts", target_os = "macos"))]
        metal_backend: std::sync::OnceLock::new(),
        #[cfg(all(feature = "metal-experts", target_os = "macos"))]
        moe_scratches: std::sync::Mutex::new(HashMap::new()),
        #[cfg(all(feature = "metal-experts", target_os = "macos"))]
        metal_ffn_layer_bufs: std::sync::OnceLock::new(),
    }
}

// ── Server helper ─────────────────────────────────────────────────────────────

async fn spawn_server_with_model(model: LoadedModel) -> String {
    let state = Arc::new(AppState {
        model_set: std::sync::RwLock::new(larql_server::state::ModelSet {
            models: vec![Arc::new(model)],
            v3_models: Vec::new(),
            aliases: Default::default(),
        }),
        router_topology: larql_server::state::RouterTopology::SingleModel,
        lifecycle: std::sync::Mutex::new(larql_server::state::LifecycleState::Idle),
        started_at: std::time::Instant::now(),
        requests_served: std::sync::atomic::AtomicU64::new(0),
        api_key: None,
        sessions: SessionManager::new(3600),
        describe_cache: DescribeCache::new(60),
        infer_timeout: std::time::Duration::from_secs(60),
        patch_sources: Default::default(),
        responses: larql_server::response_store::ResponseStore::new(),
        v3_kv: larql_server::response_kv::ResponseKvCache::new(
            larql_server::response_kv::DEFAULT_MAX_ENTRIES,
            larql_server::response_kv::DEFAULT_TTL_SECS,
        ),
        runtime: Arc::new(larql_server::runtime_stats::RuntimeRecorder::new()),
    });

    let router = single_model_router(state);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, router).await.unwrap();
    });

    format!("http://{addr}")
}

// ── Reference output ──────────────────────────────────────────────────────────

fn local_output(
    h: &[f32],
    gate_up: &[u8],
    down: &[u8],
    router_proj: &[f32],
    pre_norm: &[f32],
) -> Vec<f32> {
    let gate_up_per_expert = gate_up.len() / NUM_EXPERTS;
    let down_per_expert = down.len() / NUM_EXPERTS;
    let experts_gate_up: Vec<&[u8]> = gate_up.chunks(gate_up_per_expert).collect();
    let experts_down: Vec<&[u8]> = down.chunks(down_per_expert).collect();
    cpu_moe_forward(
        h,
        &MoeLayerWeights {
            expert_scales: larql_compute::MoeExpertScales::Inline,
            fused_row_layout: larql_compute::MoeFusedRowLayout::ContiguousHalves,
            experts_gate_up,
            experts_down,
            routing_policy: larql_compute::MoeRoutingPolicy::top_k_renorm_scaled(),
            weight_layout: larql_compute::MoeWeightLayout::default(),
            expert_data_format: larql_compute::QuantFormat::BF16,
            router_proj,
            router_scale: &[],
            router_per_expert_scale: &[],
            router_norm: &[],
            router_norm_parameter_free: false,
            router_input_scalar: 1.0,
            pre_experts_norm: pre_norm,
            post_ffn1_norm: &[],
            post_experts_norm: &[],
            num_experts: NUM_EXPERTS,
            top_k: TOP_K,
            intermediate_size: INTER,
            router_bias: &[],
            experts_gate_up_bias: &[],
            experts_down_bias: &[],
            gate_rule: larql_compute::MoeGateRule::Gated(larql_compute::Activation::Silu),
        },
        0.0,
        1e-6,
    )
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[tokio::test]
async fn expert_endpoint_single_shard_parity() {
    let gate_up = make_gate_up_bytes();
    let down = make_down_bytes();
    let router_proj = make_router_proj();
    let pre_norm = make_pre_norm();
    let h = make_input();

    let url = spawn_server_with_model(make_loaded_model(
        gate_up.clone(),
        down.clone(),
        router_proj.clone(),
        pre_norm.clone(),
    ))
    .await;

    tokio::time::sleep(std::time::Duration::from_millis(10)).await;

    let url_c = url.clone();
    let backend = tokio::task::spawn_blocking(move || {
        RemoteMoeBackend::connect(vec![ShardConfig::new(0, NUM_EXPERTS - 1, url_c)])
            .expect("connect")
    })
    .await
    .unwrap();

    let rp = router_proj.clone();
    let pn = pre_norm.clone();
    let h_c = h.clone();
    let remote_out = tokio::task::spawn_blocking(move || {
        let router = MoeRouterWeights {
            router_proj: &rp,
            router_scale: &[],
            router_per_expert_scale: &[],
            router_norm: &[],
            router_norm_parameter_free: false,
            router_input_scalar: 1.0,
            pre_experts_norm: &pn,
            post_experts_norm: &[],
            num_experts: NUM_EXPERTS,
            top_k: TOP_K,
        };
        backend.forward_moe(0, &h_c, &router, 0.0, 1e-6)
    })
    .await
    .unwrap()
    .expect("forward_moe");

    let expected = local_output(&h, &gate_up, &down, &router_proj, &pre_norm);

    assert_eq!(remote_out.len(), expected.len());
    for (i, (&got, &exp)) in remote_out.iter().zip(expected.iter()).enumerate() {
        let diff = (got - exp).abs();
        assert!(
            diff < 1e-4,
            "output[{i}]: remote={got} local={exp} diff={diff:.2e}"
        );
    }
}

#[tokio::test]
async fn expert_endpoint_two_shard_parity() {
    let gate_up = make_gate_up_bytes();
    let down = make_down_bytes();
    let router_proj = make_router_proj();
    let pre_norm = make_pre_norm();
    let h = make_input();

    // Two separate server instances, each with all expert weights.
    // Shard A owns experts 0-1, shard B owns experts 2-3.
    let url_a = spawn_server_with_model(make_loaded_model(
        gate_up.clone(),
        down.clone(),
        router_proj.clone(),
        pre_norm.clone(),
    ))
    .await;
    let url_b = spawn_server_with_model(make_loaded_model(
        gate_up.clone(),
        down.clone(),
        router_proj.clone(),
        pre_norm.clone(),
    ))
    .await;
    tokio::time::sleep(std::time::Duration::from_millis(10)).await;

    let backend = tokio::task::spawn_blocking(move || {
        RemoteMoeBackend::connect(vec![
            ShardConfig::new(0, 1, url_a),
            ShardConfig::new(2, 3, url_b),
        ])
        .expect("connect two shards")
    })
    .await
    .unwrap();

    let rp = router_proj.clone();
    let pn = pre_norm.clone();
    let h_c = h.clone();
    let remote_out = tokio::task::spawn_blocking(move || {
        let router = MoeRouterWeights {
            router_proj: &rp,
            router_scale: &[],
            router_per_expert_scale: &[],
            router_norm: &[],
            router_norm_parameter_free: false,
            router_input_scalar: 1.0,
            pre_experts_norm: &pn,
            post_experts_norm: &[],
            num_experts: NUM_EXPERTS,
            top_k: TOP_K,
        };
        backend.forward_moe(0, &h_c, &router, 0.0, 1e-6)
    })
    .await
    .unwrap()
    .expect("forward_moe two shards");

    let expected = local_output(&h, &gate_up, &down, &router_proj, &pre_norm);

    assert_eq!(remote_out.len(), expected.len());
    for (i, (&got, &exp)) in remote_out.iter().zip(expected.iter()).enumerate() {
        let diff = (got - exp).abs();
        assert!(
            diff < 1e-4,
            "output[{i}]: remote={got} local={exp} diff={diff:.2e}"
        );
    }
}

#[tokio::test]
async fn expert_endpoint_reshard_same_output() {
    let gate_up = make_gate_up_bytes();
    let down = make_down_bytes();
    let router_proj = make_router_proj();
    let pre_norm = make_pre_norm();
    let h = make_input();

    let url_a = spawn_server_with_model(make_loaded_model(
        gate_up.clone(),
        down.clone(),
        router_proj.clone(),
        pre_norm.clone(),
    ))
    .await;
    let url_b = spawn_server_with_model(make_loaded_model(
        gate_up.clone(),
        down.clone(),
        router_proj.clone(),
        pre_norm.clone(),
    ))
    .await;
    tokio::time::sleep(std::time::Duration::from_millis(10)).await;

    let url_a_c = url_a.clone();
    let backend = Arc::new(
        tokio::task::spawn_blocking(move || {
            RemoteMoeBackend::connect(vec![ShardConfig::new(0, NUM_EXPERTS - 1, url_a_c)])
                .expect("connect A")
        })
        .await
        .unwrap(),
    );

    // First call on shard A.
    let rp = router_proj.clone();
    let pn = pre_norm.clone();
    let h_c = h.clone();
    let b = backend.clone();
    let out_a = tokio::task::spawn_blocking(move || {
        let router = MoeRouterWeights {
            router_proj: &rp,
            router_scale: &[],
            router_per_expert_scale: &[],
            router_norm: &[],
            router_norm_parameter_free: false,
            router_input_scalar: 1.0,
            pre_experts_norm: &pn,
            post_experts_norm: &[],
            num_experts: NUM_EXPERTS,
            top_k: TOP_K,
        };
        b.forward_moe(0, &h_c, &router, 0.0, 1e-6)
    })
    .await
    .unwrap()
    .expect("call on A");

    // Reshard to shard B.
    let b = backend.clone();
    tokio::task::spawn_blocking(move || {
        b.reshard(vec![ShardConfig::new(0, NUM_EXPERTS - 1, url_b)])
            .expect("reshard")
    })
    .await
    .unwrap();

    // Second call on shard B — same weights, must produce same output.
    let rp = router_proj.clone();
    let pn = pre_norm.clone();
    let h_c = h.clone();
    let b = backend.clone();
    let out_b = tokio::task::spawn_blocking(move || {
        let router = MoeRouterWeights {
            router_proj: &rp,
            router_scale: &[],
            router_per_expert_scale: &[],
            router_norm: &[],
            router_norm_parameter_free: false,
            router_input_scalar: 1.0,
            pre_experts_norm: &pn,
            post_experts_norm: &[],
            num_experts: NUM_EXPERTS,
            top_k: TOP_K,
        };
        b.forward_moe(0, &h_c, &router, 0.0, 1e-6)
    })
    .await
    .unwrap()
    .expect("call on B");

    assert_eq!(out_a.len(), out_b.len());
    for (i, (&a, &b)) in out_a.iter().zip(out_b.iter()).enumerate() {
        assert!(
            (a - b).abs() < 1e-6,
            "output[{i}] changed after reshard: {a} vs {b}"
        );
    }
}

#[tokio::test]
async fn expert_endpoint_no_shard_error() {
    let gate_up = make_gate_up_bytes();
    let down = make_down_bytes();
    let pre_norm = make_pre_norm();

    let url = spawn_server_with_model(make_loaded_model(
        gate_up,
        down,
        make_router_proj(),
        pre_norm.clone(),
    ))
    .await;
    tokio::time::sleep(std::time::Duration::from_millis(10)).await;

    let url_c = url.clone();
    let backend = tokio::task::spawn_blocking(move || {
        // This shard only owns experts 0-1.
        RemoteMoeBackend::connect(vec![ShardConfig::new(0, 1, url_c)]).expect("connect")
    })
    .await
    .unwrap();

    // Router projection that makes expert 3 win overwhelmingly.
    let mut router_proj = vec![0.01f32; NUM_EXPERTS * HIDDEN];
    for j in 0..HIDDEN {
        router_proj[3 * HIDDEN + j] = 10.0;
    }

    let rp = router_proj.clone();
    let h = make_input();
    let err = tokio::task::spawn_blocking(move || {
        let router = MoeRouterWeights {
            router_proj: &rp,
            router_scale: &[],
            router_per_expert_scale: &[],
            router_norm: &[],
            router_norm_parameter_free: false,
            router_input_scalar: 1.0,
            pre_experts_norm: &pre_norm,
            post_experts_norm: &[],
            num_experts: NUM_EXPERTS,
            top_k: TOP_K,
        };
        backend.forward_moe(0, &h, &router, 0.0, 1e-6)
    })
    .await
    .unwrap();

    assert!(
        matches!(err, Err(RemoteMoeError::NoShard { expert_id: 3 })),
        "expected NoShard(3), got {err:?}"
    );
}

/// An expert id whose byte offset wraps `usize` must be refused, not served.
/// Without checked arithmetic `2^59 * stride` wraps to offset 0 in release
/// builds (both packed strides here are multiples of 32), so the server
/// would answer with expert 0's output for an expert that does not exist.
#[tokio::test]
async fn expert_endpoint_refuses_offset_overflowing_expert_id() {
    let url = spawn_server_with_model(make_loaded_model(
        make_gate_up_bytes(),
        make_down_bytes(),
        make_router_proj(),
        make_pre_norm(),
    ))
    .await;

    let wrapping_id: usize = 1 << 59;
    let resp = reqwest::Client::new()
        .post(format!("{url}/v1/expert/0/{wrapping_id}"))
        .json(&serde_json::json!({ "residual": make_input() }))
        .send()
        .await
        .expect("request");

    assert_eq!(resp.status(), reqwest::StatusCode::BAD_REQUEST);
}

/// A plain out-of-table expert id is a client error too.
#[tokio::test]
async fn expert_endpoint_refuses_expert_past_table() {
    let url = spawn_server_with_model(make_loaded_model(
        make_gate_up_bytes(),
        make_down_bytes(),
        make_router_proj(),
        make_pre_norm(),
    ))
    .await;

    let resp = reqwest::Client::new()
        .post(format!("{url}/v1/expert/0/{NUM_EXPERTS}"))
        .json(&serde_json::json!({ "residual": make_input() }))
        .send()
        .await
        .expect("request");

    assert_eq!(resp.status(), reqwest::StatusCode::BAD_REQUEST);
}
