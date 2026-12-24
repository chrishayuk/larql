//! Consumers that assume a sequential pre-norm block refuse the other two
//! by name rather than reading them as one.

use super::common::{encoded, Encoded};
use crate::format::vindex3::fixtures_bloom::miniature_bloom;
use crate::format::vindex3::fixtures_gpt_neox::miniature_gpt_neox;
use crate::format::vindex3::fixtures_gptj::miniature_gptj;
use crate::format::vindex3::fixtures_kimi::hybrid_kda_mla_f32_model;
use crate::format::vindex3::fixtures_openai_gpt::miniature_openai_gpt;
use crate::format::vindex3::fixtures_opt::miniature_opt;
use crate::format::vindex3::fixtures_routed::miniature_routed;
use crate::format::vindex3::gguf::dense::roles::assign_roles;
use crate::format::vindex3::opplan::exec::head_replay::replay_attention_heads;
use crate::format::vindex3::opplan::exec::prepared::{ExecutionSlice, PreparedOperands};
use crate::format::vindex3::opplan::exec::production::ProductionBackend;

fn refuse_by_name<M>(run: &Encoded<M>, words: &str) {
    let backend = ProductionBackend::new();
    let prepared =
        PreparedOperands::load(&run.plan, &run.store, &backend, ExecutionSlice::Full).unwrap();
    let carrier = vec![0.0; prepared.hidden()];
    let err = replay_attention_heads(&run.plan, &prepared, &backend, 0, &carrier, &[])
        .unwrap_err()
        .to_string();
    assert!(err.contains(words), "{err}");
    let err = format!("{:?}", assign_roles(&run.plan).unwrap_err());
    assert!(err.contains(words), "{err}");
}

#[test]
fn a_normed_carrier_is_refused_by_name() {
    refuse_by_name(&encoded(miniature_openai_gpt), "normalises the residual");
}

/// OPT's and BLOOM's blocks are the ordinary sequential one. What the two
/// consumers have no slot for is their biases and what each does to the
/// token embedding.
fn refuse_biases_and_input<M>(run: &Encoded<M>, input: &str) {
    let backend = ProductionBackend::new();
    let prepared =
        PreparedOperands::load(&run.plan, &run.store, &backend, ExecutionSlice::Full).unwrap();
    let carrier = vec![0.0; prepared.hidden()];
    let err = replay_attention_heads(&run.plan, &prepared, &backend, 0, &carrier, &[])
        .unwrap_err()
        .to_string();
    assert!(err.contains("bias"), "{err}");
    let err = assign_roles(&run.plan).unwrap_err().to_string();
    assert!(err.contains(input), "{err}");
}

#[test]
fn a_biased_block_with_its_own_input_operator_is_refused_by_name() {
    refuse_biases_and_input(&encoded(miniature_opt), "position table");
    refuse_biases_and_input(
        &encoded(miniature_bloom),
        "normalised with a learned weight and bias",
    );
}

#[test]
fn parallel_branches_are_refused_by_name() {
    refuse_by_name(&encoded(miniature_gpt_neox), "in parallel");
    refuse_by_name(&encoded(miniature_gptj), "in parallel");
}

/// With the block made an ordinary one, the head's bias still stops the
/// GGUF export.
#[test]
fn a_head_bias_is_refused_by_name() {
    let mut run = encoded(miniature_gptj);
    for layer in &mut run.plan.layers {
        layer.sublayer_order = Default::default();
    }
    let err = assign_roles(&run.plan).unwrap_err().to_string();
    assert!(err.contains("the output head carries a bias"), "{err}");
}

/// The GGUF lowering binds dense FFNs under softmax attention, and names
/// whatever else a layer carries.
#[test]
fn a_layer_the_dense_gguf_has_no_roles_for_is_refused_by_name() {
    let refused = |plan: &_| assign_roles(plan).unwrap_err().to_string();
    let mut routed = encoded(miniature_routed).plan;
    let why = refused(&routed);
    assert!(why.contains("layer 0 has a routed FFN"), "{why}");
    routed.layers[0].ffn = None;
    let why = refused(&routed);
    assert!(why.contains("layer 0 has no FFN"), "{why}");
    let why = refused(&encoded(hybrid_kda_mla_f32_model).plan);
    assert!(why.contains("binds softmax attention only"), "{why}");
}
