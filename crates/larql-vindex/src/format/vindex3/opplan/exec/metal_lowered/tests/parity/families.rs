//! What each Metal arm does with a family whose operators it has only some
//! of: run them all, or refuse by name before any work.

use std::path::Path;

use larql_compute_metal::MetalBackend;

use super::{miniature, Miniature};
use crate::format::vindex3::fixtures_opt::{
    miniature_opt, miniature_opt_with, OptForm, OptMiniature, OPT_TOKENS,
};
use crate::format::vindex3::opplan::exec::backend::WeightFormat;
use crate::format::vindex3::opplan::exec::device::DevicePlanBackend;
use crate::format::vindex3::opplan::exec::execute_plan;

const PROMPT: usize = 3;
const DECODED: usize = 5;

/// What the interpreter over the Metal device says to this plan.
fn interpreter_refusal(run: &Miniature, tokens: &[u32]) -> String {
    let gpu = MetalBackend::new().expect("a Metal device and its shaders");
    let device = DevicePlanBackend::new(gpu, "metal-under-test", WeightFormat::F32);
    execute_plan(&run.plan, &run.store, tokens, &device)
        .err()
        .expect("must be refused")
        .to_string()
}

fn opt_gelu(dir: &Path) -> OptMiniature {
    let form = OptForm {
        config: serde_json::json!({ "activation_function": "gelu" }),
        ..OptForm::default()
    };
    miniature_opt_with(dir, form)
}

fn opt_unbiased(dir: &Path) -> OptMiniature {
    let form = OptForm {
        config: serde_json::json!({ "enable_bias": false }),
        biases: false,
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
fn relu_is_refused_by_name_on_both_arms() {
    let run = miniature(miniature_opt);
    let why = run.refused();
    assert!(
        why.contains("no ungated kernel for activation Relu"),
        "{why}"
    );
    let why = interpreter_refusal(&run, &OPT_TOKENS);
    assert!(
        why.contains("FFN projection biases are not lowered"),
        "{why}"
    );
    // Without the biases, the activation is what the interpreter names.
    let why = interpreter_refusal(&miniature(opt_unbiased), &OPT_TOKENS);
    assert!(
        why.contains("ungated-FFN kernel for activation Relu"),
        "{why}"
    );
}
