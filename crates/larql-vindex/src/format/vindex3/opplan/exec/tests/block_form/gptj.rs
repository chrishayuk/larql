//! GPT-J: one norm read by two parallel branches, a rotary over adjacent
//! pairs, a bias on the output head.

use super::common::{
    assert_visible, blockers, encoded, max_abs_diff, named, refusal, PARITY_TOLERANCE,
};
use super::independent::{
    add, attend, gelu_exact, gelu_tanh, layer_norm, linear, rotate, rotate_adjacent, unembed, Rows,
};
use crate::format::vindex3::fixtures_gptj::{
    miniature_gptj, miniature_gptj_with, GptJForm, GptJMiniature, GPTJ_EPS, GPTJ_HEAD_DIM,
    GPTJ_HIDDEN, GPTJ_INNER, GPTJ_ROTARY_BASE, GPTJ_ROTARY_DIM, GPTJ_TOKENS, GPTJ_VOCAB,
};
use crate::format::vindex3::graph::NormPlacement;
use crate::format::vindex3::opplan::exec::prepared::{ExecutionSlice, PreparedOperands};
use crate::format::vindex3::opplan::exec::production::ProductionBackend;
use crate::format::vindex3::plan::plan_system;
use larql_models::config::{PositionPolicy, SublayerOrder};
use serde_json::json;

/// How Q and K are rotated.
#[derive(Clone, Copy)]
enum Rotary {
    /// Adjacent pairs over `rotated` dimensions, at frequencies over
    /// `basis`.
    Adjacent { rotated: usize, basis: usize },
    /// Dimension `f` with `f + width / 2`, every other family's pairing.
    Halves,
}

/// Where the FFN branch reads.
#[derive(Clone, Copy, PartialEq)]
enum FfnInput {
    /// The one norm's output, of the carrier that entered the layer.
    SharedNorm,
    /// The one norm, of the carrier the attention has written to.
    AfterAttention,
    /// The carrier itself: the second norm "missing".
    Unnormed,
}

/// What the forward computes; the default is the declared model, and each
/// field changed is what a build that got one fact wrong would do.
#[derive(Clone, Copy)]
struct Run {
    rotary: Rotary,
    ffn: FfnInput,
    act: fn(f64) -> f64,
    head_bias: bool,
}

impl Default for Run {
    fn default() -> Self {
        Self {
            rotary: Rotary::Adjacent {
                rotated: GPTJ_ROTARY_DIM,
                basis: GPTJ_ROTARY_DIM,
            },
            ffn: FfnInput::SharedNorm,
            act: gelu_tanh,
            head_bias: true,
        }
    }
}

/// `GPTJForCausalLM.forward`, the last position's logits.
fn forward(m: &GptJMiniature, tokens: &[u32], run: Run) -> Vec<f32> {
    let (h, hd) = (GPTJ_HIDDEN, GPTJ_HEAD_DIM);
    let unbiased = vec![0.0; h];
    let mut xs: Rows = tokens
        .iter()
        .map(|&t| {
            let row = &m.wte[t as usize * h..][..h];
            row.iter().map(|v| f64::from(*v)).collect()
        })
        .collect();
    for l in &m.layers {
        let norm = |x: &Vec<f64>| layer_norm(x, &l.ln_1_w, &l.ln_1_b, GPTJ_EPS);
        let read: Rows = xs.iter().map(norm).collect();
        let project =
            |w: &[f32]| -> Rows { read.iter().map(|x| linear(x, w, &unbiased)).collect() };
        let (mut q, mut k, v) = (project(&l.q_w), project(&l.k_w), project(&l.v_w));
        for rows in [&mut q, &mut k] {
            match run.rotary {
                Rotary::Adjacent { rotated, basis } => {
                    rotate_adjacent(rows, hd, rotated, basis, GPTJ_ROTARY_BASE)
                }
                Rotary::Halves => rotate(rows, hd, GPTJ_ROTARY_DIM, GPTJ_ROTARY_BASE),
            }
        }
        for ((x, mixed), read) in xs.iter_mut().zip(&attend(&q, &k, &v, hd)).zip(read) {
            let entered = x.clone();
            add(x, &linear(mixed, &l.out_w, &unbiased));
            let read = match run.ffn {
                FfnInput::SharedNorm => read,
                FfnInput::AfterAttention => norm(x),
                FfnInput::Unnormed => entered,
            };
            let up: Vec<f64> = linear(&read, &l.fc_in_w, &l.fc_in_b)
                .into_iter()
                .map(run.act)
                .collect();
            add(x, &linear(&up, &l.fc_out_w, &l.fc_out_b));
        }
    }
    let last = layer_norm(xs.last().unwrap(), &m.ln_f_w, &m.ln_f_b, GPTJ_EPS);
    let mut logits = unembed(&last, &m.lm_head_w);
    if run.head_bias {
        logits
            .iter_mut()
            .zip(&m.lm_head_b)
            .for_each(|(l, b)| *l += b);
    }
    logits
}

fn with_config(config: serde_json::Value) -> GptJForm {
    GptJForm {
        config,
        ..Default::default()
    }
}

#[test]
fn every_way_of_running_matches_the_reference_forward_and_no_mistake_does() {
    let run = encoded(miniature_gptj);
    let right = Run::default();
    let want = forward(&run.model, &GPTJ_TOKENS, right);
    let adjacent = |rotated, basis| Rotary::Adjacent { rotated, basis };
    #[rustfmt::skip]
    let mistakes = [
        ("pairs across half the width", Run { rotary: Rotary::Halves, ..right }),
        ("the whole head rotated", Run { rotary: adjacent(GPTJ_HEAD_DIM, GPTJ_HEAD_DIM), ..right }),
        ("frequencies over the whole head", Run { rotary: adjacent(GPTJ_ROTARY_DIM, GPTJ_HEAD_DIM), ..right }),
        ("no position at all", Run { rotary: adjacent(0, GPTJ_ROTARY_DIM), ..right }),
        ("the FFN after the attention", Run { ffn: FfnInput::AfterAttention, ..right }),
        ("an unnormed FFN", Run { ffn: FfnInput::Unnormed, ..right }),
        ("the exact GELU", Run { act: gelu_exact, ..right }),
        ("no bias on the head", Run { head_bias: false, ..right }),
    ];
    for (mistake, wrong) in mistakes {
        assert_visible(mistake, &want, &forward(&run.model, &GPTJ_TOKENS, wrong));
    }
    run.assert_matches(&GPTJ_TOKENS, &want);
}

/// Every readout of a prepared image adds the bias, whole or gathered.
#[test]
fn the_lens_and_a_gathered_head_carry_the_bias() {
    let run = encoded(miniature_gptj);
    let backend = ProductionBackend::new();
    let prepared =
        PreparedOperands::load(&run.plan, &run.store, &backend, ExecutionSlice::Full).unwrap();
    let carrier: Vec<f32> = (0..GPTJ_HIDDEN).map(|i| (i as f32 * 0.7).sin()).collect();
    let wide: Vec<f64> = carrier.iter().map(|v| f64::from(*v)).collect();
    let m = &run.model;
    let normed = layer_norm(&wide, &m.ln_f_w, &m.ln_f_b, GPTJ_EPS);
    let want: Vec<f32> = unembed(&normed, &m.lm_head_w)
        .iter()
        .zip(&m.lm_head_b)
        .map(|(l, b)| l + b)
        .collect();
    let lens = prepared.head_logits(&backend, &carrier).unwrap().unwrap();
    assert!(max_abs_diff(&want, &lens) < PARITY_TOLERANCE);
    let whole = prepared.readout_carrier(&backend, &carrier).unwrap();
    assert_eq!(whole, lens);

    let ids = [GPTJ_VOCAB as u32 - 1, 0, 7];
    let gathered = prepared.select_output_head(&ids).unwrap();
    let some = prepared
        .readout_carrier_selected(&backend, &carrier, &gathered)
        .unwrap();
    let expected: Vec<f32> = ids.iter().map(|&t| want[t as usize]).collect();
    assert!(max_abs_diff(&expected, &some) < PARITY_TOLERANCE);
    assert!(prepared.select_output_head(&[GPTJ_VOCAB as u32]).is_err());
}

/// `hf-internal-testing`'s GPT-J declares `hidden_act: gelu` and
/// `intermediate_size: 37` beside the two keys the model reads.
#[test]
fn keys_the_model_never_reads_change_nothing() {
    let run = encoded(|dir| {
        let config = json!({
            "hidden_act": "gelu", "intermediate_size": 37, "is_decoder": false,
            "attention_probs_dropout_prob": 0.1, "hidden_dropout_prob": 0.1,
            "scale_attn_weights": false, "type_vocab_size": 16,
        });
        miniature_gptj_with(dir, with_config(config))
    });
    let want = forward(&run.model, &GPTJ_TOKENS, Run::default());
    run.assert_matches(&GPTJ_TOKENS, &want);
}

#[test]
fn a_declared_activation_and_width_are_the_ones_that_run() {
    let run = encoded(|dir| {
        let form = GptJForm {
            config: json!({ "activation_function": "gelu", "n_inner": GPTJ_INNER }),
            silent: &["tie_word_embeddings", "layer_norm_epsilon"],
            ..Default::default()
        };
        miniature_gptj_with(dir, form)
    });
    let exact = Run {
        act: gelu_exact,
        ..Run::default()
    };
    run.assert_matches(&GPTJ_TOKENS, &forward(&run.model, &GPTJ_TOKENS, exact));
}

#[test]
fn the_plan_states_one_norm_two_branches_and_the_rotated_width() {
    let checkpoint = tempfile::tempdir().unwrap();
    miniature_gptj(checkpoint.path());
    let system = plan_system(&named(checkpoint.path()));
    assert!(system.admissible, "{:?}", system.summary);
    let surface = system.graph.components[0].execution.as_ref().unwrap();
    assert_eq!(
        surface.norm.placement,
        Some(NormPlacement::PreParallelShared)
    );
    assert!(surface.head.as_ref().unwrap().bias);

    let plan = encoded(miniature_gptj).plan;
    let output = plan.output.unwrap();
    assert_eq!(output.bias.unwrap().shape, [GPTJ_VOCAB]);
    for layer in &plan.layers {
        assert_eq!(layer.sublayer_order, SublayerOrder::Parallel);
        assert_eq!(layer.pre_attention_norm, layer.pre_ffn_norm);
        assert_eq!(
            layer.attention.softmax().unwrap().position,
            PositionPolicy::InterleavedRope {
                theta: GPTJ_ROTARY_BASE,
                rotary_dim: GPTJ_ROTARY_DIM
            }
        );
    }
}

/// `null` selects a path of the reference that rotates nothing it could
/// run, and no head can turn half a pair or more dimensions than it has.
/// Silence is the class default of 64, wider than this head.
#[test]
fn a_rotated_width_no_head_can_hold_is_refused() {
    let why = "the width must be even, at least one pair, and within the head";
    for width in [json!(null), json!(0), json!(3), json!(GPTJ_HEAD_DIM + 2)] {
        let form = with_config(json!({ "rotary_dim": width }));
        let err = refusal(|dir| miniature_gptj_with(dir, form));
        assert!(err.contains(why), "{width}: {err}");
    }
    let silent = GptJForm {
        silent: &["rotary_dim"],
        ..Default::default()
    };
    let err = refusal(|dir| miniature_gptj_with(dir, silent));
    assert!(
        err.contains("an interleaved rotary over 64 dimensions"),
        "{err}"
    );
}

/// The base is the reference's constant: a declared one is not obeyed, so
/// it must not pass unremarked.
#[test]
fn a_declared_rotary_base_the_model_ignores_is_refused_by_name() {
    let found =
        blockers(|dir| miniature_gptj_with(dir, with_config(json!({ "rope_theta": 5000.0 }))));
    assert!(!found.is_empty());
    assert!(found.iter().all(|key| key == "rope_theta"), "{found:?}");
}

#[test]
fn a_head_missing_either_tensor_is_refused() {
    let expected: [(&'static [&'static str], &str); 3] = [
        (&["weight"], "an output-head bias is declared: expected one"),
        (&["bias"], "an output-head bias is declared: expected one"),
        (&[], "the component owns no output-head object"),
    ];
    for (head, why) in expected {
        let form = GptJForm {
            head,
            ..Default::default()
        };
        let err = refusal(|dir| miniature_gptj_with(dir, form));
        assert!(err.contains(why), "{head:?}: {err}");
    }
}

/// A second norm nothing reads is a different block, not a spare tensor.
#[test]
fn a_second_norm_is_refused() {
    let form = GptJForm {
        second_norm: true,
        ..Default::default()
    };
    let found = blockers(|dir| miniature_gptj_with(dir, form));
    let surface = "target.execution_surface";
    assert!(found.iter().any(|key| key == surface), "{found:?}");
}

/// The bias is held resident beside the head, counted, and one value per
/// logit or nothing.
#[test]
fn the_heads_bias_is_counted_and_must_fit_the_vocabulary() {
    let mut run = encoded(miniature_gptj);
    let backend = ProductionBackend::new();
    let glue = |plan: &_| {
        PreparedOperands::load(plan, &run.store, &backend, ExecutionSlice::Full)
            .map(|prepared| prepared.residency_census().glue.widened_f32)
    };
    let mut plan = run.plan.clone();
    let output = plan.output.as_mut().unwrap();
    let bias = output.bias.take();
    let bias_bytes = GPTJ_VOCAB * std::mem::size_of::<f32>();
    assert_eq!(glue(&run.plan).unwrap(), glue(&plan).unwrap() + bias_bytes);

    let short = run.plan.layers[0].pre_attention_norm.clone().unwrap().bias;
    assert!(bias.is_some() && short.is_some());
    run.plan.output.as_mut().unwrap().bias = short;
    let loaded = PreparedOperands::load(&run.plan, &run.store, &backend, ExecutionSlice::Full);
    let err = loaded.err().unwrap().to_string();
    let words = format!("bias holds {GPTJ_HIDDEN} values for {GPTJ_VOCAB} logits");
    assert!(err.contains(&words), "{err}");
}
