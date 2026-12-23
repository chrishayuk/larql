//! A quant decode step that fails partway leaves the cache where it found it.

use super::*;
use larql_inference::ffn::NullFfn;
use larql_inference::layer_executor::LocalWalkExecutor;
use larql_inference::test_utils::{make_test_vindex, make_test_weights};

/// The layer whose attention cannot run: past the first, so one layer has
/// already appended its row when the step fails.
const BROKEN_LAYER: usize = 1;
const PROMPT: [u32; 2] = [0, 1];

fn rows(engine: &TurboQuantEngine) -> Vec<usize> {
    engine.layers.iter().map(|layer| layer.num_vecs).collect()
}

/// Drive `decode` on a model that lost a tensor, then on the whole model, and
/// compare the retry with an engine that never failed.
fn retry_matches_a_clean_step(
    decode: impl Fn(
        &mut TurboQuantEngine,
        &ModelWeights,
        &VectorIndex,
    ) -> Result<Array2<f32>, EngineError>,
) {
    let weights = make_test_weights();
    let index = make_test_vindex(&weights);
    let mut broken = make_test_weights();
    let lost = broken.arch.attn_q_key(BROKEN_LAYER);
    broken.tensors.remove(&lost).expect("the fixture has it");

    let backend = larql_compute::cpu_backend();
    let prefilled = || {
        let mut engine = TurboQuantEngine::new(4);
        engine
            .prefill_quant(&weights, &NullFfn, &index, &PROMPT, &*backend)
            .expect("prefill");
        engine
    };
    let (mut engine, mut clean) = (prefilled(), prefilled());
    let before = rows(&engine);
    decode(&mut engine, &broken, &index).expect_err("a tensor is missing");
    assert_eq!(rows(&engine), before);
    assert_eq!(
        decode(&mut engine, &weights, &index).expect("retry"),
        decode(&mut clean, &weights, &index).expect("clean")
    );
}

#[test]
fn a_failed_cpu_quant_step_can_be_retried() {
    let backend = larql_compute::cpu_backend();
    retry_matches_a_clean_step(|engine, weights, index| {
        engine.decode_step_quant(weights, &NullFfn, index, 2, &*backend)
    });
}

#[test]
fn a_failed_executor_step_can_be_retried() {
    let backend = larql_compute::cpu_backend();
    let executor = LocalWalkExecutor::new(&*backend);
    retry_matches_a_clean_step(|engine, weights, index| {
        engine.decode_step_quant_via_executor(weights, &executor, &NullFfn, index, 2)
    });
}
