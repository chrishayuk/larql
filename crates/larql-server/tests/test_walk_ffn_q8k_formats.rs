//! `/v1/walk-ffn-q8k` against the model's own weight formats and activation.
//!
//! The Metal path is fixed at Q4_K weights and tanh-GELU gating. It used to be
//! taken for every model, so the default extract (Q6_K down) and every SiLU
//! family got wrong FFN outputs with a 200. The same assertions hold without
//! `metal-experts`, where the CPU path answers.

mod common;

use axum::body::Body;
use axum::http::{header, Request, StatusCode};
use common::synthetic_q4k_vindex::build_with;
use larql_compute::cpu::ops::q4k_q8k_dot::{quantize_x_to_q8k, Q8KActivation};
use larql_vindex::ndarray::Array2;
use larql_vindex::{DownProjFormat, KquantWriteOptions};
use tower::ServiceExt;

/// One super-block, the smallest width the Q8K wire accepts.
const WIDTH: usize = 256;
const LAYER: usize = 1;
/// Room for the Q8K kernels' activation rounding, and far below the distance
/// between the arms.
const TOLERANCE: f32 = 0.02;

/// Small enough that the fixture's ramp weights give gate values of order one,
/// where SiLU and GELU differ.
fn activation() -> Q8KActivation {
    let x: Vec<f32> = (0..WIDTH).map(|i| (i as f32).sin() * 0.001).collect();
    quantize_x_to_q8k(&x)
}

fn dequantised(q8k: &Q8KActivation) -> Array2<f32> {
    let x = q8k
        .qs
        .iter()
        .enumerate()
        .map(|(i, &q)| q8k.d[i / WIDTH] * f32::from(q))
        .collect();
    Array2::from_shape_vec((1, WIDTH), x).expect("one row")
}

fn worst_relative(got: &[f32], want: &[f32]) -> f32 {
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(scale > 0.0, "an all-zero reference compares nothing");
    got.iter()
        .zip(want)
        .fold(0.0f32, |m, (g, w)| m.max((g - w).abs() / scale))
}

/// Post `rows` copies of the activation, check each response row against the
/// format-aware f32 forward, and return that reference.
async fn check(hidden_act: &str, down_proj: DownProjFormat, rows: usize) -> Vec<f32> {
    let kquant = KquantWriteOptions {
        down_proj,
        ..Default::default()
    };
    let fixture = build_with(WIDTH, WIDTH, hidden_act, kquant);
    let (model, _fixture) = common::model_from_q4k_fixture("synthetic", fixture);
    let q8k = activation();
    let want = {
        let patched = model.patched.read().await;
        let weights = model.get_or_load_weights().expect("fixture weights");
        larql_inference::vindex::kquant_ffn_forward_layer(
            &*weights.arch,
            patched.base(),
            LAYER,
            &dequantised(&q8k),
        )
        .into_raw_vec_and_offset()
        .0
    };

    let app = larql_server::routes::single_model_router(common::state(vec![model.clone()]));
    let entries = vec![(LAYER, &q8k); rows];
    let resp = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/walk-ffn-q8k")
                .header(header::CONTENT_TYPE, larql_inference::Q8K_BATCH_CT)
                .body(Body::from(larql_inference::encode_q8k_batch_request(
                    &entries,
                )))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let decoded = larql_inference::decode_q8k_batch_response_entries(&bytes).unwrap();
    assert_eq!(decoded.len(), rows);
    for (layer, got) in &decoded {
        assert_eq!(*layer, LAYER);
        let worst = worst_relative(got, &want);
        assert!(
            worst < TOLERANCE,
            "{hidden_act} with {down_proj:?} down, {rows} row(s): off by {worst}"
        );
    }

    #[cfg(all(feature = "metal-experts", target_os = "macos"))]
    {
        let bufs = model
            .metal_ffn_layer_bufs
            .get()
            .expect("the Metal path was considered");
        assert_eq!(
            !bufs.is_empty(),
            hidden_act != "silu" && matches!(down_proj, DownProjFormat::Q4K),
            "{hidden_act} with {down_proj:?} down took the wrong path"
        );
    }
    want
}

#[tokio::test(flavor = "multi_thread")]
async fn q8k_output_follows_the_models_formats_and_activation() {
    let mut silu_and_gelu = Vec::new();
    for hidden_act in ["silu", "gelu_pytorch_tanh"] {
        for down_proj in [DownProjFormat::Q6K, DownProjFormat::Q4K] {
            check(hidden_act, down_proj, 1).await;
            silu_and_gelu.push(check(hidden_act, down_proj, 2).await);
        }
    }
    assert!(
        worst_relative(&silu_and_gelu[0], &silu_and_gelu[2]) > 2.0 * TOLERANCE,
        "the fixture cannot tell SiLU from GELU"
    );
}
