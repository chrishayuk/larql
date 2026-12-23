//! A second prefill replaces the stream instead of extending it.

use super::*;
use larql_inference::ffn::{NullFfn, WeightFfn};
use larql_inference::test_utils::{
    make_synthetic_e2b_like_weights, make_test_q4k_vindex, make_test_q4k_weights, make_test_weights,
};

/// Narrower than the first prompt, so the abandoned stream has closed a window.
const WINDOW: usize = 3;
const FIRST: [u32; 5] = [4, 5, 6, 7, 8];
const SECOND: [u32; 2] = [0, 1];

#[test]
fn a_second_prefill_matches_a_fresh_engine() {
    let weights = make_test_weights();
    let ffn = WeightFfn { weights: &weights };
    let mut fresh = WindowedCheckpointEngine::new(WINDOW);
    let mut reused = WindowedCheckpointEngine::new(WINDOW);
    reused.prefill(&weights, &ffn, &FIRST).expect("first");

    let want = fresh.prefill(&weights, &ffn, &SECOND).expect("fresh");
    let got = reused.prefill(&weights, &ffn, &SECOND).expect("second");
    assert_eq!(got, want);
    assert_eq!(reused.window_tokens(), SECOND.len());
    assert_eq!(reused.cold_bytes(), fresh.cold_bytes());
    assert_eq!(
        reused.decode_step(&weights, &ffn, 2).expect("decode"),
        fresh.decode_step(&weights, &ffn, 2).expect("decode")
    );
}

#[test]
fn a_second_quant_prefill_matches_a_fresh_engine() {
    let weights = make_test_q4k_weights();
    let index = make_test_q4k_vindex(&weights);
    let backend = larql_compute::CpuBackend;
    let mut fresh = WindowedCheckpointEngine::new(WINDOW);
    let mut reused = WindowedCheckpointEngine::new(WINDOW);
    reused
        .prefill_quant(&weights, &NullFfn, &index, &FIRST, &backend)
        .expect("first");
    let want = fresh
        .prefill_quant(&weights, &NullFfn, &index, &SECOND, &backend)
        .expect("fresh");
    let got = reused
        .prefill_quant(&weights, &NullFfn, &index, &SECOND, &backend)
        .expect("second");
    assert_eq!(got, want);
    assert_eq!(reused.dispatch_path(), fresh.dispatch_path());
}

#[test]
fn a_failed_prefill_keeps_the_previous_stream() {
    let weights = make_test_weights();
    let ffn = WeightFfn { weights: &weights };
    let mut engine = WindowedCheckpointEngine::new(WINDOW);
    engine.prefill(&weights, &ffn, &FIRST).expect("first");
    let held = (engine.window_tokens(), engine.cold_bytes());

    let refused = make_synthetic_e2b_like_weights();
    let error = engine
        .prefill(&refused, &WeightFfn { weights: &refused }, &SECOND)
        .expect_err("shared K/V is refused");
    assert!(error.engine_state_is_retryable());
    assert_eq!((engine.window_tokens(), engine.cold_bytes()), held);
    engine.decode_step(&weights, &ffn, 2).expect("still usable");
}
