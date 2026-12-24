//! The blocks that are not `h += attn(norm(h)); h += ffn(norm(h))`: both
//! branches on the carrier entering the layer, norms on the carrier itself,
//! and no norm before a branch; and the rotary over a prefix of each head
//! that the first of them comes with.

use std::path::Path;

use larql_models::config::{PositionPolicy, RotaryFrequencyBasis, SublayerOrder};

use super::{miniature, Mutate};
use crate::format::vindex3::fixtures_gpt2::{miniature_gpt2, GPT2_TOKENS};
use crate::format::vindex3::fixtures_gpt_neox::{
    miniature_gpt_neox_with, GptNeoxForm, GptNeoxMiniature, NEOX_TOKENS,
};
use crate::format::vindex3::fixtures_openai_gpt::{
    miniature_openai_gpt_with, OpenAiGptForm, OpenAiGptMiniature, GPT1_TOKENS,
};
use crate::format::vindex3::opplan::{CarrierNormsOp, ComponentOpPlan};

const L: usize = 1;
const PROMPT: usize = 3;
const DECODED: usize = 5;
const OTHER_EPS: f64 = 1e-1;

/// Without the registered buffers, whose values are checked against the
/// config and would not survive the harness's f16 rounding.
fn neox(dir: &Path) -> GptNeoxMiniature {
    let form = GptNeoxForm {
        buffers: false,
        ..GptNeoxForm::default()
    };
    miniature_gpt_neox_with(dir, form)
}

fn gpt1(dir: &Path) -> OpenAiGptMiniature {
    let form = OpenAiGptForm {
        buffers: false,
        ..OpenAiGptForm::default()
    };
    miniature_openai_gpt_with(dir, form)
}

fn rotary(plan: &mut ComponentOpPlan) -> (&mut f64, &mut RotaryFrequencyBasis) {
    let position = &mut plan.layers[L].attention.softmax_mut().unwrap().position;
    match position {
        PositionPolicy::PartialRope {
            rotary_fraction,
            basis,
            ..
        } => (rotary_fraction, basis),
        other => panic!("not a partial rotary: {other:?}"),
    }
}

fn carrier(plan: &mut ComponentOpPlan) -> &mut CarrierNormsOp {
    plan.layers[L].carrier_norms.as_mut().unwrap()
}

#[test]
fn a_parallel_block_with_a_rotary_prefix_runs_every_fact_it_declares() {
    let run = miniature(neox);
    let order = run.plan.layers[L].sublayer_order;
    assert_eq!(order, SublayerOrder::Parallel, "the fixture's form");
    let mutations: &[(&str, Mutate)] = &[
        ("the block order", |p| {
            p.layers[L].sublayer_order = SublayerOrder::Sequential
        }),
        ("the rotary fraction", |p| *rotary(p).0 *= 2.0),
        ("the rotary basis", |p| {
            *rotary(p).1 = RotaryFrequencyBasis::HeadWidth
        }),
        ("the rotary", |p| {
            p.layers[L].attention.softmax_mut().unwrap().position = PositionPolicy::None
        }),
        ("the FFN's own norm", |p| p.layers[L].pre_ffn_norm = None),
        ("the attention's own norm", |p| {
            p.layers[L].pre_attention_norm = None
        }),
    ];
    run.assert_reads_every_fact(&NEOX_TOKENS, mutations);
}

/// Moving the carrier norms stands for dropping them: with no norm left on
/// the carrier the logits grow past what an absolute tolerance can judge.
#[test]
fn a_carrier_normed_block_runs_every_fact_it_declares() {
    let run = miniature(gpt1);
    assert!(run.plan.final_norm.is_none(), "the fixture's form");
    let mutations: &[(&str, Mutate)] = &[
        ("the carrier norms, moved to the branch outputs", |p| {
            let CarrierNormsOp { attention, ffn } = p.layers[L].carrier_norms.take().unwrap();
            p.layers[L].post_attention_norm = Some(attention);
            p.layers[L].post_ffn_norm = Some(ffn);
        }),
        ("the attention carrier norm's bias", |p| {
            carrier(p).attention.bias = None
        }),
        ("the FFN carrier norm's bias", |p| {
            carrier(p).ffn.bias = None
        }),
        ("the FFN carrier norm's epsilon", |p| {
            carrier(p).ffn.eps = OTHER_EPS
        }),
        ("the block order", |p| {
            p.layers[L].sublayer_order = SublayerOrder::Parallel
        }),
        ("a final norm", |p| {
            p.final_norm = Some(carrier(p).ffn.clone())
        }),
    ];
    run.assert_reads_every_fact(&GPT1_TOKENS, mutations);
}

/// Norms on the branch outputs and none before the branches.
#[test]
fn a_branch_without_a_pre_norm_reads_the_carrier() {
    let mut run = miniature(miniature_gpt2);
    for layer in &mut run.plan.layers {
        layer.post_attention_norm = layer.pre_attention_norm.take();
        layer.post_ffn_norm = layer.pre_ffn_norm.take();
    }
    run.assert_reads_every_fact(
        &GPT2_TOKENS,
        &[
            ("an added pre-attention norm", |p| {
                p.layers[L].pre_attention_norm = p.layers[L].post_attention_norm.clone()
            }),
            ("an added pre-FFN norm", |p| {
                p.layers[L].pre_ffn_norm = p.layers[L].post_ffn_norm.clone()
            }),
        ],
    );
    run.assert_every_arm_agrees(&GPT2_TOKENS[..PROMPT], DECODED);
}

#[test]
fn every_arm_agrees_on_each_block() {
    miniature(neox).assert_every_arm_agrees(&NEOX_TOKENS[..PROMPT], DECODED);
    miniature(gpt1).assert_every_arm_agrees(&GPT1_TOKENS[..PROMPT], DECODED);
}
