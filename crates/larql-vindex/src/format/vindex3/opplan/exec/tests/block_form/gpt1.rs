//! GPT-1: norms on the carrier, no final norm, GELU under its own name.

use super::common::{assert_visible, encoded, named, refusal};
use super::independent::{add, attend, conv1d, gelu_exact, gelu_tanh, layer_norm, unembed, Rows};
use crate::format::vindex3::fixtures_openai_gpt::{
    miniature_openai_gpt, miniature_openai_gpt_with, OpenAiGptForm, OpenAiGptMiniature, GPT1_EPS,
    GPT1_HEAD_DIM, GPT1_HIDDEN, GPT1_TOKENS,
};
use crate::format::vindex3::graph::NormPlacement;
use crate::format::vindex3::plan::plan_system;
use larql_models::config::{FinalNorm, SublayerOrder};

/// What a build that ignored one declaration would compute.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Run {
    AsDeclared,
    /// GPT-2's block over the same tensors.
    PreNorm,
    /// `afn: "gelu"` read as `hidden_act: "gelu"`.
    ExactGelu,
}

/// `OpenAIGPTLMHeadModel.forward`, the last position's logits.
pub(super) fn forward(m: &OpenAiGptMiniature, tokens: &[u32], run: Run) -> Vec<f32> {
    let h = GPT1_HIDDEN;
    let pre = run == Run::PreNorm;
    let act = if run == Run::ExactGelu {
        gelu_exact
    } else {
        gelu_tanh
    };
    let mut xs: Rows = tokens
        .iter()
        .enumerate()
        .map(|(p, &t)| {
            let token = &m.tokens_embed[t as usize * h..][..h];
            let position = &m.positions_embed[p * h..][..h];
            token
                .iter()
                .zip(position)
                .map(|(a, b)| f64::from(*a) + f64::from(*b))
                .collect()
        })
        .collect();
    for l in &m.layers {
        let ln_1 = |x: &[f64]| layer_norm(x, &l.ln_1_w, &l.ln_1_b, GPT1_EPS);
        let ln_2 = |x: &[f64]| layer_norm(x, &l.ln_2_w, &l.ln_2_b, GPT1_EPS);
        let fused: Rows = xs
            .iter()
            .map(|x| {
                let read = if pre { ln_1(x) } else { x.clone() };
                conv1d(&read, &l.c_attn_w, &l.c_attn_b)
            })
            .collect();
        let part = |n: usize| -> Rows { fused.iter().map(|r| r[n * h..][..h].to_vec()).collect() };
        let mixed = attend(&part(0), &part(1), &part(2), GPT1_HEAD_DIM);
        for (x, mixed) in xs.iter_mut().zip(&mixed) {
            add(x, &conv1d(mixed, &l.attn_c_proj_w, &l.attn_c_proj_b));
            if !pre {
                *x = ln_1(x);
            }
            let read = if pre { ln_2(x) } else { x.clone() };
            let up: Vec<f64> = conv1d(&read, &l.c_fc_w, &l.c_fc_b)
                .into_iter()
                .map(act)
                .collect();
            add(x, &conv1d(&up, &l.mlp_c_proj_w, &l.mlp_c_proj_b));
            if !pre {
                *x = ln_2(x);
            }
        }
    }
    unembed(xs.last().unwrap(), &m.tokens_embed)
}

#[test]
fn every_way_of_running_matches_the_reference_forward_and_no_mistake_does() {
    let run = encoded(miniature_openai_gpt);
    let want = forward(&run.model, &GPT1_TOKENS, Run::AsDeclared);
    for (mistake, wrong) in [("pre-norm", Run::PreNorm), ("exact GELU", Run::ExactGelu)] {
        assert_visible(mistake, &want, &forward(&run.model, &GPT1_TOKENS, wrong));
    }
    run.assert_matches(&GPT1_TOKENS, &want);
}

#[test]
fn the_plan_norms_the_carrier_and_ends_without_a_norm() {
    let checkpoint = tempfile::tempdir().unwrap();
    miniature_openai_gpt(checkpoint.path());
    let system = plan_system(&named(checkpoint.path()));
    assert!(system.admissible, "{:?}", system.summary);
    let surface = system.graph.components[0].execution.as_ref().unwrap();
    assert_eq!(surface.norm.placement, Some(NormPlacement::PostResidual));
    assert_eq!(surface.norm.final_site, FinalNorm::Absent);

    let plan = encoded(miniature_openai_gpt).plan;
    assert!(plan.final_norm.is_none());
    for layer in &plan.layers {
        assert!(layer.carrier_norms.is_some());
        assert!(layer.pre_attention_norm.is_none() && layer.pre_ffn_norm.is_none());
        assert_eq!(layer.sublayer_order, SublayerOrder::Sequential);
        assert!(layer.block_departure().unwrap().contains("normalises"));
    }
}

/// A silent `afn` runs the class default; a word outside GPT-1's table is
/// not one this build may guess at.
#[test]
fn afn_is_read_in_gpt1s_own_words() {
    let silent = encoded(|dir| {
        let form = OpenAiGptForm {
            afn: None,
            buffers: false,
            ..Default::default()
        };
        miniature_openai_gpt_with(dir, form)
    });
    let want = forward(&silent.model, &GPT1_TOKENS, Run::AsDeclared);
    silent.assert_matches(&GPT1_TOKENS, &want);

    let checkpoint = tempfile::tempdir().unwrap();
    let form = OpenAiGptForm {
        afn: Some("quick_gelu"),
        ..Default::default()
    };
    miniature_openai_gpt_with(checkpoint.path(), form);
    assert!(!plan_system(&named(checkpoint.path())).admissible);
}

#[test]
fn a_final_norm_the_family_does_not_have_is_refused() {
    let err = refusal(|dir| {
        let form = OpenAiGptForm {
            final_norm: true,
            ..Default::default()
        };
        miniature_openai_gpt_with(dir, form)
    });
    assert!(err.contains("declares no final norm"), "{err}");
}
