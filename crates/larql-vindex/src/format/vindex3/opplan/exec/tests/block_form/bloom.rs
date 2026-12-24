//! BLOOM: ALiBi, a LayerNorm on the token embeddings, per-head fused
//! Q/K/V.

use super::common::{assert_visible, blockers, encoded, named, refusal};
use super::independent::{
    add, attend_biased, gelu_exact, gelu_tanh, layer_norm, linear, unembed, Rows,
};
use crate::format::vindex3::fixtures_bloom::{
    miniature_bloom, miniature_bloom_with, BloomForm, BloomMiniature, BLOOM_EPS, BLOOM_HEADS,
    BLOOM_HEAD_DIM, BLOOM_HIDDEN, BLOOM_INNER, BLOOM_TOKENS,
};
use crate::format::vindex3::graph::NormPlacement;
use crate::format::vindex3::opplan::exec::production::ProductionBackend;
use crate::format::vindex3::opplan::exec::source_head::SourceHeadCapture;
use crate::format::vindex3::plan::plan_system;
use larql_models::config::{NormType, PositionPolicy};
use serde_json::json;

type Slopes = [f64; BLOOM_HEADS];

/// `build_alibi_tensor`'s slopes for six heads: four of the four-head
/// series, then the first and third of the eight-head one.
const SLOPES: Slopes = [
    1.0 / 4.0,
    1.0 / 16.0,
    1.0 / 64.0,
    1.0 / 256.0,
    1.0 / 2.0,
    1.0 / 8.0,
];

/// What the forward computes; the default is the declared model, and each
/// field changed is what a build that got one fact wrong would do.
#[derive(Clone, Copy)]
struct Run {
    slopes: Slopes,
    embedding_norm: bool,
    embedding_bias: bool,
    /// Split `query_key_value` in thirds, as GPT-2's is.
    thirds: bool,
    act: fn(f64) -> f64,
    /// Add each branch to its norm's output
    /// (`apply_residual_connection_post_layernorm`).
    residual_after_norm: bool,
}

impl Default for Run {
    fn default() -> Self {
        Self {
            slopes: SLOPES,
            embedding_norm: true,
            embedding_bias: true,
            thirds: false,
            act: gelu_tanh,
            residual_after_norm: false,
        }
    }
}

/// `BloomForCausalLM.forward`, the last position's logits. The bias is the
/// reference's own spelling: the slope times the KEY's position.
fn forward(m: &BloomMiniature, tokens: &[u32], run: Run) -> Vec<f32> {
    const PARTS: usize = 3;
    let (h, hd) = (BLOOM_HIDDEN, BLOOM_HEAD_DIM);
    let unbiased = vec![0.0; h];
    let mut xs: Rows = tokens
        .iter()
        .map(|&t| {
            let row = &m.word_embeddings[t as usize * h..][..h];
            let row: Vec<f64> = row.iter().map(|v| f64::from(*v)).collect();
            let bias = if run.embedding_bias {
                &m.embedding_norm_b
            } else {
                &unbiased
            };
            if run.embedding_norm {
                layer_norm(&row, &m.embedding_norm_w, bias, BLOOM_EPS)
            } else {
                row
            }
        })
        .collect();
    for l in &m.layers {
        let read: Rows = xs
            .iter()
            .map(|x| layer_norm(x, &l.input_norm_w, &l.input_norm_b, BLOOM_EPS))
            .collect();
        let fused: Rows = read.iter().map(|x| linear(x, &l.qkv_w, &l.qkv_b)).collect();
        let part = |n: usize| -> Rows {
            let split = |row: &Vec<f64>| -> Vec<f64> {
                if run.thirds {
                    return row[n * h..][..h].to_vec();
                }
                (0..BLOOM_HEADS)
                    .flat_map(|head| row[(head * PARTS + n) * hd..][..hd].to_vec())
                    .collect()
            };
            fused.iter().map(split).collect()
        };
        let mixed = attend_biased(&part(0), &part(1), &part(2), hd, |head, _, key| {
            run.slopes[head] * key as f64
        });
        for ((x, mixed), read) in xs.iter_mut().zip(&mixed).zip(read) {
            if run.residual_after_norm {
                *x = read;
            }
            add(x, &linear(mixed, &l.dense_w, &l.dense_b));
            let normed = layer_norm(x, &l.post_norm_w, &l.post_norm_b, BLOOM_EPS);
            let up: Vec<f64> = linear(&normed, &l.up_w, &l.up_b)
                .into_iter()
                .map(run.act)
                .collect();
            if run.residual_after_norm {
                *x = normed;
            }
            add(x, &linear(&up, &l.down_w, &l.down_b));
        }
    }
    let last = layer_norm(xs.last().unwrap(), &m.ln_f_w, &m.ln_f_b, BLOOM_EPS);
    unembed(&last, &m.word_embeddings)
}

fn with_config(config: serde_json::Value) -> BloomForm {
    BloomForm {
        config,
        ..Default::default()
    }
}

#[test]
fn every_way_of_running_matches_the_reference_forward_and_no_mistake_does() {
    let run = encoded(miniature_bloom);
    let right = Run::default();
    let want = forward(&run.model, &BLOOM_TOKENS, right);
    let heads = BLOOM_HEADS as f64;
    let one_series: Slopes = std::array::from_fn(|h| (-8.0 * (h + 1) as f64 / heads).exp2());
    let mut consecutive = SLOPES;
    // The eight-head series' second term where its third belongs.
    consecutive[BLOOM_HEADS - 1] = 1.0 / 4.0;
    #[rustfmt::skip]
    let mistakes = [
        ("no position at all", Run { slopes: [0.0; BLOOM_HEADS], ..right }),
        ("distance rewarded", Run { slopes: SLOPES.map(|s| -s), ..right }),
        ("one slope series for six heads", Run { slopes: one_series, ..right }),
        ("the extra heads' slopes consecutive", Run { slopes: consecutive, ..right }),
        ("no embedding norm", Run { embedding_norm: false, ..right }),
        ("an embedding norm without its bias", Run { embedding_bias: false, ..right }),
        ("a split in thirds", Run { thirds: true, ..right }),
        ("the exact GELU", Run { act: gelu_exact, ..right }),
        ("branches added to their norms", Run { residual_after_norm: true, ..right }),
    ];
    for (mistake, wrong) in mistakes {
        assert_visible(mistake, &want, &forward(&run.model, &BLOOM_TOKENS, wrong));
    }
    run.assert_matches(&BLOOM_TOKENS, &want);
}

/// The names a `BloomForCausalLM` saves, and `BloomConfig`'s own spellings.
#[test]
fn the_prefixed_layout_and_canonical_keys_are_the_same_model() {
    let run = encoded(|dir| {
        let config = json!({
            "hidden_size": BLOOM_HIDDEN, "n_embed": null,
            "n_head": BLOOM_HEADS, "num_attention_heads": null,
            "slow_but_exact": false,
        });
        let form = BloomForm {
            prefix: "transformer.",
            ..with_config(config)
        };
        miniature_bloom_with(dir, form)
    });
    let want = forward(&run.model, &BLOOM_TOKENS, Run::default());
    run.assert_matches(&BLOOM_TOKENS, &want);
}

#[test]
fn the_plan_states_the_bias_and_the_norm_and_no_other_position() {
    let checkpoint = tempfile::tempdir().unwrap();
    miniature_bloom(checkpoint.path());
    let system = plan_system(&named(checkpoint.path()));
    assert!(system.admissible, "{:?}", system.summary);
    let surface = system.graph.components[0].execution.as_ref().unwrap();
    assert_eq!(surface.norm.placement, Some(NormPlacement::PreOnly));

    let plan = encoded(miniature_bloom).plan;
    let embedding = plan.embedding.unwrap();
    assert!(embedding.position.is_none());
    let norm = embedding.norm.unwrap();
    assert_eq!((norm.kind, norm.affine), (NormType::LayerNorm, true));
    let operands = embedding.norm_operands.unwrap();
    assert_eq!(operands.weight.shape, [BLOOM_HIDDEN]);
    assert_eq!(operands.weight.object, "target.embedding_norm");
    assert_eq!(operands.weight.object, operands.bias.object);
    for layer in &plan.layers {
        let attention = layer.attention.softmax().unwrap();
        assert_eq!(attention.position, PositionPolicy::Alibi);
        assert_eq!(attention.num_q_heads, BLOOM_HEADS);
        assert_eq!(
            layer
                .ffn
                .as_ref()
                .unwrap()
                .dense()
                .unwrap()
                .intermediate_size,
            BLOOM_INNER
        );
    }
}

/// The norm the family declares must be there, whole.
#[test]
fn an_embedding_norm_that_is_missing_or_partial_is_refused() {
    let expected: [(&'static [&'static str], &str); 2] = [
        (&[], "component owns no embedding-norm object"),
        (&["weight"], "expected one `weight` and one `bias` tensor"),
    ];
    for (embedding_norm, why) in expected {
        let err = refusal(|dir| {
            let form = BloomForm {
                embedding_norm,
                ..Default::default()
            };
            miniature_bloom_with(dir, form)
        });
        assert!(err.contains(why), "{err}");
    }
}

/// Each declaration this build has no operator for blocks the plan under
/// its own name.
#[test]
fn what_is_not_implemented_is_refused_by_name() {
    for key in ["apply_residual_connection_post_layernorm", "slow_but_exact"] {
        let found = blockers(|dir| miniature_bloom_with(dir, with_config(json!({ key: true }))));
        assert_eq!(found, [key]);
    }
}

/// The replay recomputes scores without the bias, so it must say so.
#[test]
fn a_source_head_replay_is_refused_by_name() {
    let run = encoded(miniature_bloom);
    let backend = ProductionBackend::new();
    let mut session = run.session(&backend);
    let mut capture = SourceHeadCapture::at([(0, 0, 0)]);
    session
        .step_observed(BLOOM_TOKENS[0], &mut capture)
        .unwrap();
    let err = capture
        .get(0, 0, 0)
        .unwrap()
        .replay_with_values(&run.plan, &Default::default())
        .unwrap_err()
        .to_string();
    assert!(err.contains("ALiBi"), "{err}");
}
