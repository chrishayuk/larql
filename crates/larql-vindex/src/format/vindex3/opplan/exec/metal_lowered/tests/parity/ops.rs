//! LayerNorm, its bias, the ungated FFN and its biases, each declared
//! activation, and the position table.

use larql_models::config::{Activation, NormType};

use super::{miniature, Miniature, Mutate};
use crate::format::vindex3::fixtures_gpt2::{miniature_gpt2, GPT2_TOKENS};
use crate::format::vindex3::fixtures_gpt_neo::{miniature_gpt_neo, NEO_TOKENS};
use crate::format::vindex3::opplan::{ComponentOpPlan, FfnOp, LayerFfn, NormOp};

/// The layer a mutation lands on; not 0, so a lowering that read every
/// layer's facts off the first is caught.
const L: usize = 1;
const OTHER_EPS: f64 = 1e-3;
/// Prompt tokens before the decode; the rest of the miniature's prompt is
/// left for the chain to generate.
const PROMPT: usize = 3;
const DECODED: usize = 5;

fn final_norm(plan: &mut ComponentOpPlan) -> &mut NormOp {
    plan.final_norm.as_mut().unwrap()
}

fn pre_attention(plan: &mut ComponentOpPlan) -> &mut NormOp {
    plan.layers[L].pre_attention_norm.as_mut().unwrap()
}

fn pre_ffn(plan: &mut ComponentOpPlan) -> &mut NormOp {
    plan.layers[L].pre_ffn_norm.as_mut().unwrap()
}

fn dense(plan: &mut ComponentOpPlan) -> &mut FfnOp {
    match &mut plan.layers[L].ffn {
        Some(LayerFfn::Dense(op)) => op,
        other => panic!("not dense: {other:?}"),
    }
}

/// Each fact dropped, or replaced by its nearest neighbour.
const FACTS: &[(&str, Mutate)] = &[
    ("the final norm's bias", |p| final_norm(p).bias = None),
    ("the pre-attention norm's bias", |p| {
        pre_attention(p).bias = None
    }),
    ("the pre-FFN norm's bias", |p| pre_ffn(p).bias = None),
    ("the final norm's kind", |p| {
        final_norm(p).kind = NormType::RmsNorm
    }),
    ("the pre-attention norm's kind", |p| {
        pre_attention(p).kind = NormType::RmsNorm
    }),
    ("the pre-FFN norm's kind", |p| {
        pre_ffn(p).kind = NormType::RmsNorm
    }),
    ("the final norm's epsilon", |p| {
        final_norm(p).eps = OTHER_EPS
    }),
    ("the pre-FFN norm's weight offset", |p| {
        pre_ffn(p).weight_offset = 1.0
    }),
    ("the up bias", |p| dense(p).up_bias = None),
    ("the down bias", |p| dense(p).down_bias = None),
    ("the activation, as SiLU", |p| {
        dense(p).activation = Activation::Silu
    }),
    ("the position table", |p| {
        p.embedding.as_mut().unwrap().position = None
    }),
];

#[test]
fn a_learned_position_layer_norm_stack_runs_every_fact_it_declares() {
    miniature(miniature_gpt2).assert_reads_every_fact(&GPT2_TOKENS, FACTS);
}

/// The other learned-position family: unbiased Q/K/V, unscaled scores and a
/// sliding layer whose window binds inside the prompt.
#[test]
fn a_sliding_learned_position_stack_runs_every_fact_it_declares() {
    let mutations: &[(&str, Mutate)] = &[("the window", |p| {
        p.layers[L].attention.softmax_mut().unwrap().window = Some(NEO_TOKENS.len())
    })];
    miniature(miniature_gpt_neo).assert_reads_every_fact(&NEO_TOKENS, mutations);
}

/// A post-norm on each branch output, LayerNorm with a bias: the four-norm
/// placement's own two sites.
#[test]
fn a_layer_norm_on_a_branch_output_runs_before_the_residual() {
    let mut run = miniature(miniature_gpt2);
    for layer in &mut run.plan.layers {
        layer.post_attention_norm = layer.pre_attention_norm.clone();
        layer.post_ffn_norm = layer.pre_ffn_norm.clone();
    }
    run.assert_reads_every_fact(
        &GPT2_TOKENS,
        &[
            ("the post-attention norm", |p| {
                p.layers[L].post_attention_norm = None
            }),
            ("the post-attention norm's bias", |p| {
                p.layers[L].post_attention_norm.as_mut().unwrap().bias = None
            }),
            ("the post-FFN norm", |p| p.layers[L].post_ffn_norm = None),
            ("the post-FFN norm's bias", |p| {
                p.layers[L].post_ffn_norm.as_mut().unwrap().bias = None
            }),
        ],
    );
    run.assert_every_arm_agrees(&GPT2_TOKENS[..PROMPT], DECODED);
}

fn arms(run: &Miniature, tokens: &[u32]) {
    run.assert_every_arm_agrees(&tokens[..PROMPT], DECODED);
}

#[test]
fn greedy_decode_and_a_verify_block_agree_with_stepping() {
    arms(&miniature(miniature_gpt2), &GPT2_TOKENS);
    arms(&miniature(miniature_gpt_neo), &NEO_TOKENS);
}
