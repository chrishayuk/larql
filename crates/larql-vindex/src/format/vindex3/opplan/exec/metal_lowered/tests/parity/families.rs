//! What each Metal arm does with a family whose operators it has only some
//! of: run them all, or refuse by name before any work.

use std::path::Path;

use larql_compute_metal::MetalBackend;

use super::{assert_close, miniature, Miniature};
use crate::format::vindex3::fixtures_bloom::{miniature_bloom, BLOOM_TOKENS};
use crate::format::vindex3::fixtures_gptj::{miniature_gptj, GPTJ_TOKENS};
use crate::format::vindex3::fixtures_opt::{
    miniature_opt, miniature_opt_with, OptForm, OptMiniature, OPT_TOKENS,
};
use crate::format::vindex3::opplan::exec::backend::WeightFormat;
use crate::format::vindex3::opplan::exec::device::DevicePlanBackend;
use crate::format::vindex3::opplan::exec::production::ProductionBackend;
use crate::format::vindex3::opplan::exec::{execute_plan, ExecutionTrace};

const PROMPT: usize = 3;
const DECODED: usize = 5;

/// The interpreter over the Metal device computes what the CPU does.
fn assert_interpreter_agrees(run: &Miniature, tokens: &[u32]) {
    let gpu = MetalBackend::new().expect("a Metal device and its shaders");
    let device = DevicePlanBackend::new(gpu, "metal-under-test", WeightFormat::F32);
    let host = ProductionBackend::new();
    let logits = |trace: ExecutionTrace| trace.logits.expect("the plan has an output op");
    let cpu = logits(execute_plan(&run.plan, &run.store, tokens, &host).unwrap());
    let metal = logits(execute_plan(&run.plan, &run.store, tokens, &device).unwrap());
    assert_close("interpreter over Metal", &[cpu], &[metal]);
}

fn opt_gelu(dir: &Path) -> OptMiniature {
    let form = OptForm {
        config: serde_json::json!({ "activation_function": "gelu" }),
        ..OptForm::default()
    };
    miniature_opt_with(dir, form)
}

/// The position table's two leading rows are gone before the device binds
/// it, in every arm that gathers a row.
#[test]
fn a_position_table_that_starts_late_is_gathered_by_position() {
    let run = miniature(opt_gelu);
    run.assert_reads_every_fact(
        &OPT_TOKENS,
        &[("the position table", |p| {
            p.embedding.as_mut().unwrap().position = None
        })],
    );
    run.assert_every_arm_agrees(&OPT_TOKENS[..PROMPT], DECODED);
}

#[test]
fn relu_is_refused_by_the_lowering_and_run_by_the_interpreter() {
    let run = miniature(miniature_opt);
    let why = run.refused();
    assert!(
        why.contains("no ungated kernel for activation Relu"),
        "{why}"
    );
    assert_interpreter_agrees(&run, &OPT_TOKENS);
}

/// The lowering stops at BLOOM's embedding norm; with that gone, at ALiBi.
/// The interpreter shares the host's scores and runs both.
#[test]
fn bloom_is_refused_by_the_lowering_and_run_by_the_interpreter() {
    let mut run = miniature(miniature_bloom);
    let why = run.refused();
    assert!(why.contains("the embedding norm"), "{why}");
    assert_interpreter_agrees(&run, &BLOOM_TOKENS);
    run.plan.embedding.as_mut().unwrap().norm = None;
    let why = run.refused();
    assert!(why.contains("ALiBi"), "{why}");
}

/// The lowering stops at GPT-J's biased head; with that gone, at its
/// rotary, whose pairs the kernel would take from the wrong places.
#[test]
fn gptj_is_refused_by_the_lowering_and_run_by_the_interpreter() {
    let mut run = miniature(miniature_gptj);
    let why = run.refused();
    assert!(why.contains("a bias on the logits"), "{why}");
    assert_interpreter_agrees(&run, &GPTJ_TOKENS);
    run.plan.output.as_mut().unwrap().bias = None;
    let why = run.refused();
    assert!(why.contains("an interleaved rotary"), "{why}");
}
