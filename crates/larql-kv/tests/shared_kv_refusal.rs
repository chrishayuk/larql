//! A model whose later layers attend with an earlier layer's K/V cannot run on
//! the per-layer engines, which give each layer its own. They used to serve
//! it with the wrong K/V; they must name the reason instead.

use larql_compute::CpuBackend;
use larql_inference::ffn::BackendFfn;
use larql_inference::forward::NoopHook;
use larql_inference::test_utils::{
    make_synthetic_e2b_like_weights, make_synthetic_ple_weights_own_kv,
};
use larql_inference::ModelWeights;
use larql_kv::generation::kv_prefill_run;
use larql_kv::EngineKind;

const PROMPT: [u32; 3] = [0, 1, 2];

/// Every engine that walks the layers itself. The fixture has four layers.
const PER_LAYER_ENGINES: [&str; 7] = [
    "standard",
    "markov-rs",
    "markov-rs-codec",
    "boundary-per-layer:layers=4",
    "turbo-quant",
    "unlimited-context:window=64",
    "boundary-kv",
];

fn prefill(spec: &str, weights: &ModelWeights) -> Result<(), String> {
    let ffn = BackendFfn {
        weights,
        backend: &CpuBackend,
    };
    EngineKind::from_name(spec)
        .expect("the spec parses")
        .build(larql_inference::cpu_engine_backend())
        .prefill(weights, &ffn, &PROMPT)
        .map(|_| ())
        .map_err(|error| error.to_string())
}

#[test]
fn every_per_layer_engine_refuses_shared_kv_by_name() {
    let shared = make_synthetic_e2b_like_weights();
    let own = make_synthetic_ple_weights_own_kv();
    for spec in PER_LAYER_ENGINES {
        let error = prefill(spec, &shared).expect_err(spec);
        assert!(error.contains("K/V"), "{spec}: {error}");
        prefill(spec, &own).unwrap_or_else(|error| panic!("{spec}: {error}"));
    }
}

#[test]
fn the_cached_generation_loop_refuses_shared_kv_by_name() {
    let weights = make_synthetic_e2b_like_weights();
    let ffn = BackendFfn {
        weights: &weights,
        backend: &CpuBackend,
    };
    let error = kv_prefill_run(
        larql_inference::WeightsView::dense(&weights),
        &ffn,
        &PROMPT,
        None,
        None,
        &mut NoopHook,
    )
    .expect_err("refused");
    assert!(error.to_string().contains("K/V"), "{error}");
}
