//! GPT-NeoX: parallel branches, per-head fused Q/K/V, a partial rotary.

use super::common::{assert_visible, encoded, named, refusal};
use super::independent::{
    add, attend, gelu_exact, gelu_tanh, layer_norm, linear, rotate, unembed, Rows,
};
use crate::format::vindex3::fixtures_gpt_neox::{
    miniature_gpt_neox, miniature_gpt_neox_with, GptNeoxForm, GptNeoxMiniature, NEOX_EPS,
    NEOX_HEADS, NEOX_HEAD_DIM, NEOX_HIDDEN, NEOX_ROTARY_BASE, NEOX_ROTARY_PCT, NEOX_TOKENS,
};
use crate::format::vindex3::graph::NormPlacement;
use crate::format::vindex3::plan::plan_system;
use larql_models::config::{FinalNorm, SublayerOrder};

/// What the forward computes; the default is the declared model, and each
/// field changed is what a build that ignored one declaration would do.
#[derive(Clone, Copy)]
pub(super) struct Run {
    pub parallel: bool,
    /// Split `query_key_value` in thirds, as GPT-2's is.
    pub thirds: bool,
    pub rotary_pct: f64,
    pub act: fn(f64) -> f64,
}

impl Default for Run {
    fn default() -> Self {
        Self {
            parallel: true,
            thirds: false,
            rotary_pct: NEOX_ROTARY_PCT,
            act: gelu_exact,
        }
    }
}

/// `GPTNeoXForCausalLM.forward`, the last position's logits.
pub(super) fn forward(m: &GptNeoxMiniature, tokens: &[u32], run: Run) -> Vec<f32> {
    const PARTS: usize = 3;
    let (h, hd) = (NEOX_HIDDEN, NEOX_HEAD_DIM);
    let mut xs: Rows = tokens
        .iter()
        .map(|&t| {
            let row = &m.embed_in[t as usize * h..][..h];
            row.iter().map(|v| f64::from(*v)).collect()
        })
        .collect();
    for l in &m.layers {
        let fused: Rows = xs
            .iter()
            .map(|x| {
                let read = layer_norm(x, &l.input_norm_w, &l.input_norm_b, NEOX_EPS);
                linear(&read, &l.qkv_w, &l.qkv_b)
            })
            .collect();
        let part = |n: usize| -> Rows {
            let split = |row: &Vec<f64>| -> Vec<f64> {
                if run.thirds {
                    return row[n * h..][..h].to_vec();
                }
                (0..NEOX_HEADS)
                    .flat_map(|head| row[(head * PARTS + n) * hd..][..hd].to_vec())
                    .collect()
            };
            fused.iter().map(split).collect()
        };
        let (mut q, mut k, v) = (part(0), part(1), part(2));
        let rotated = (hd as f64 * run.rotary_pct) as usize;
        rotate(&mut q, hd, rotated, NEOX_ROTARY_BASE);
        rotate(&mut k, hd, rotated, NEOX_ROTARY_BASE);
        let mixed = attend(&q, &k, &v, hd);
        for (x, mixed) in xs.iter_mut().zip(&mixed) {
            let entering = x.clone();
            add(x, &linear(mixed, &l.dense_w, &l.dense_b));
            let read = if run.parallel { &entering } else { &*x };
            let normed = layer_norm(read, &l.post_norm_w, &l.post_norm_b, NEOX_EPS);
            let up: Vec<f64> = linear(&normed, &l.up_w, &l.up_b)
                .into_iter()
                .map(run.act)
                .collect();
            add(x, &linear(&up, &l.down_w, &l.down_b));
        }
    }
    let last = layer_norm(
        xs.last().unwrap(),
        &m.final_norm_w,
        &m.final_norm_b,
        NEOX_EPS,
    );
    unembed(&last, &m.embed_out)
}

#[test]
fn every_way_of_running_matches_the_reference_forward_and_no_mistake_does() {
    let run = encoded(miniature_gpt_neox);
    let right = Run::default();
    let want = forward(&run.model, &NEOX_TOKENS, right);
    let whole_head = 1.0;
    for (mistake, wrong) in [
        (
            "sequential branches",
            Run {
                parallel: false,
                ..right
            },
        ),
        (
            "a split in thirds",
            Run {
                thirds: true,
                ..right
            },
        ),
        (
            "a full rotary",
            Run {
                rotary_pct: whole_head,
                ..right
            },
        ),
        (
            "no rotary",
            Run {
                rotary_pct: 0.0,
                ..right
            },
        ),
        (
            "the tanh GELU",
            Run {
                act: gelu_tanh,
                ..right
            },
        ),
    ] {
        assert_visible(mistake, &want, &forward(&run.model, &NEOX_TOKENS, wrong));
    }
    run.assert_matches(&NEOX_TOKENS, &want);
}

/// A checkpoint silent on the block and the rotary runs the class
/// defaults: parallel, and a quarter of each head.
#[test]
fn a_silent_config_runs_the_class_defaults() {
    let run = encoded(|dir| {
        let form = GptNeoxForm {
            parallel: None,
            rotary_pct: None,
            ..Default::default()
        };
        miniature_gpt_neox_with(dir, form)
    });
    let want = forward(&run.model, &NEOX_TOKENS, Run::default());
    run.assert_matches(&NEOX_TOKENS, &want);
}

#[test]
fn declared_variants_run_as_declared() {
    for (parallel, rotary_pct) in [(false, NEOX_ROTARY_PCT), (true, 1.0), (true, 0.5)] {
        let run = encoded(|dir| {
            let form = GptNeoxForm {
                parallel: Some(parallel),
                rotary_pct: Some(rotary_pct),
                ..Default::default()
            };
            miniature_gpt_neox_with(dir, form)
        });
        let declared = Run {
            parallel,
            rotary_pct,
            ..Default::default()
        };
        run.assert_matches(&NEOX_TOKENS, &forward(&run.model, &NEOX_TOKENS, declared));
        assert!(run
            .plan
            .layers
            .iter()
            .all(|l| l.block_departure().is_some() == parallel));
    }
}

#[test]
fn the_plan_runs_both_branches_off_the_entering_carrier() {
    let checkpoint = tempfile::tempdir().unwrap();
    miniature_gpt_neox(checkpoint.path());
    let system = plan_system(&named(checkpoint.path()));
    assert!(system.admissible, "{:?}", system.summary);
    let surface = system.graph.components[0].execution.as_ref().unwrap();
    assert_eq!(surface.norm.placement, Some(NormPlacement::PreParallel));
    assert_eq!(surface.norm.final_site, FinalNorm::Present);

    let plan = encoded(miniature_gpt_neox).plan;
    assert!(plan.final_norm.is_some());
    for layer in &plan.layers {
        assert_eq!(layer.sublayer_order, SublayerOrder::Parallel);
        assert!(layer.carrier_norms.is_none());
        assert!(layer.pre_attention_norm.is_some() && layer.pre_ffn_norm.is_some());
        assert!(layer.block_departure().unwrap().contains("parallel"));
    }
}

/// The registered frequencies are checked against the declared rotation,
/// and an untied model without its head has lost it.
#[test]
fn a_checkpoint_that_contradicts_itself_is_refused() {
    let err = refusal(|dir| {
        let form = GptNeoxForm {
            stored_base: 2.0 * NEOX_ROTARY_BASE,
            ..Default::default()
        };
        miniature_gpt_neox_with(dir, form)
    });
    assert!(
        err.contains("refusing to exclude") && err.contains("inv_freq"),
        "{err}"
    );
    let err = refusal(|dir| {
        let form = GptNeoxForm {
            head: false,
            ..Default::default()
        };
        miniature_gpt_neox_with(dir, form)
    });
    assert!(err.to_lowercase().contains("head"), "{err}");
}
