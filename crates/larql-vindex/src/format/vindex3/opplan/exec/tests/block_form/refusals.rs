//! Consumers that assume a sequential pre-norm block refuse the other two
//! by name rather than reading them as one.

use super::common::{encoded, Encoded};
use crate::format::vindex3::fixtures_gpt_neox::miniature_gpt_neox;
use crate::format::vindex3::fixtures_openai_gpt::miniature_openai_gpt;
use crate::format::vindex3::fixtures_opt::miniature_opt;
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

/// OPT's block is the ordinary sequential one. What the two consumers have
/// no slot for is its biases and its position table.
#[test]
fn a_biased_block_with_a_position_table_is_refused_by_name() {
    let run = encoded(miniature_opt);
    let backend = ProductionBackend::new();
    let prepared =
        PreparedOperands::load(&run.plan, &run.store, &backend, ExecutionSlice::Full).unwrap();
    let carrier = vec![0.0; prepared.hidden()];
    let err = replay_attention_heads(&run.plan, &prepared, &backend, 0, &carrier, &[])
        .unwrap_err()
        .to_string();
    assert!(err.contains("bias"), "{err}");
    let err = assign_roles(&run.plan).unwrap_err().to_string();
    assert!(err.contains("position table"), "{err}");
}

#[test]
fn parallel_branches_are_refused_by_name() {
    refuse_by_name(&encoded(miniature_gpt_neox), "in parallel");
}
