//! OPT: a position table that starts two rows late, a ReLU MLP, and a block
//! whose norms sit where `do_layer_norm_before` says.

use super::common::{assert_visible, blockers, encoded, named, refusal};
use super::independent::{add, attend, gelu_exact, layer_norm, linear, unembed, Rows};
use crate::format::vindex3::fixtures_opt::{
    miniature_opt, miniature_opt_with, OptForm, OptMiniature, OPT_EPS, OPT_HEAD_DIM, OPT_HIDDEN,
    OPT_INNER, OPT_POSITIONS, OPT_ROW_OFFSET, OPT_TOKENS,
};
use crate::format::vindex3::graph::NormPlacement;
use crate::format::vindex3::opplan::exec::prepared::{ExecutionSlice, PreparedOperands};
use crate::format::vindex3::opplan::exec::production::ProductionBackend;
use crate::format::vindex3::plan::plan_system;
use larql_models::config::{FinalNorm, InputPositionEncoding};
use serde_json::json;

/// What the forward computes; the default is the declared model, and each
/// field changed is what a build that ignored one declaration would do.
#[derive(Clone, Copy)]
pub(super) struct Run {
    pub(super) row_offset: usize,
    pub(super) act: fn(f64) -> f64,
    pub(super) norms_before: bool,
    pub(super) final_norm: bool,
    pub(super) biases: bool,
}

fn relu(x: f64) -> f64 {
    x.max(0.0)
}

impl Run {
    pub(super) const DECLARED: Self = Self {
        row_offset: OPT_ROW_OFFSET,
        act: relu,
        norms_before: true,
        final_norm: true,
        biases: true,
    };
}

impl Default for Run {
    fn default() -> Self {
        Self::DECLARED
    }
}

/// `OPTForCausalLM.forward`, the last position's logits.
pub(super) fn forward(m: &OptMiniature, tokens: &[u32], run: Run) -> Vec<f32> {
    let h = OPT_HIDDEN;
    let zeros = [0.0f32; OPT_INNER];
    let bias = |stored: &[f32]| -> Vec<f32> {
        if run.biases {
            stored.to_vec()
        } else {
            zeros[..stored.len()].to_vec()
        }
    };
    let mut xs: Rows = tokens
        .iter()
        .enumerate()
        .map(|(p, &t)| {
            let w = m.token_width;
            let token = widen(&m.embed_tokens[t as usize * w..][..w]);
            let position = &m.embed_positions[(p + run.row_offset) * h..][..h];
            let mut row = if w == h {
                token
            } else {
                linear(&token, &m.project_in, &zeros[..h])
            };
            add(&mut row, &widen(position));
            row
        })
        .collect();
    for l in &m.layers {
        let attn_norm = |x: &[f64]| layer_norm(x, &l.attn_norm_w, &l.attn_norm_b, OPT_EPS);
        let ffn_norm = |x: &[f64]| layer_norm(x, &l.ffn_norm_w, &l.ffn_norm_b, OPT_EPS);
        let read: Rows = xs
            .iter()
            .map(|x| {
                if run.norms_before {
                    attn_norm(x)
                } else {
                    x.clone()
                }
            })
            .collect();
        let part = |w: &[f32], b: &[f32]| -> Rows {
            let b = bias(b);
            read.iter().map(|x| linear(x, w, &b)).collect()
        };
        let mixed = attend(
            &part(&l.q_w, &l.q_b),
            &part(&l.k_w, &l.k_b),
            &part(&l.v_w, &l.v_b),
            OPT_HEAD_DIM,
        );
        for (x, mixed) in xs.iter_mut().zip(&mixed) {
            add(x, &linear(mixed, &l.o_w, &bias(&l.o_b)));
            if !run.norms_before {
                *x = attn_norm(x);
            }
            let read = if run.norms_before {
                ffn_norm(x)
            } else {
                x.clone()
            };
            let up: Vec<f64> = linear(&read, &l.fc1_w, &bias(&l.fc1_b))
                .into_iter()
                .map(run.act)
                .collect();
            add(x, &linear(&up, &l.fc2_w, &bias(&l.fc2_b)));
            if !run.norms_before {
                *x = ffn_norm(x);
            }
        }
    }
    let last = xs.last().unwrap();
    let mut read = last.clone();
    if run.final_norm {
        read = layer_norm(last, &m.final_norm_w, &m.final_norm_b, OPT_EPS);
    }
    if m.token_width != h {
        read = linear(&read, &m.project_out, &zeros[..m.token_width]);
    }
    unembed(&read, &m.embed_tokens)
}

fn widen(row: &[f32]) -> Vec<f64> {
    row.iter().map(|v| f64::from(*v)).collect()
}

pub(super) fn with_config(config: serde_json::Value) -> OptForm {
    OptForm {
        config,
        ..Default::default()
    }
}

#[test]
fn every_way_of_running_matches_the_reference_forward_and_no_mistake_does() {
    let run = encoded(miniature_opt);
    let right = Run::default();
    let want = forward(&run.model, &OPT_TOKENS, right);
    #[rustfmt::skip]
    let mistakes = [
        ("the first row as position 0", Run { row_offset: 0, ..right }),
        ("GELU for ReLU", Run { act: gelu_exact, ..right }),
        ("no activation", Run { act: |x| x, ..right }),
        ("norms on the carrier", Run { norms_before: false, ..right }),
        ("no final norm", Run { final_norm: false, ..right }),
        ("no projection biases", Run { biases: false, ..right }),
    ];
    for (mistake, wrong) in mistakes {
        assert_visible(mistake, &want, &forward(&run.model, &OPT_TOKENS, wrong));
    }
    run.assert_matches(&OPT_TOKENS, &want);
}

/// The 350M checkpoint's block: norms after each residual add, and no final
/// norm.
#[test]
fn norms_after_the_residual_run_as_gpt1s_block_does() {
    let run = encoded(|dir| {
        let form = OptForm {
            final_norm: false,
            ..with_config(json!({ "do_layer_norm_before": false }))
        };
        miniature_opt_with(dir, form)
    });
    let declared = Run {
        norms_before: false,
        final_norm: false,
        ..Default::default()
    };
    run.assert_matches(&OPT_TOKENS, &forward(&run.model, &OPT_TOKENS, declared));
    assert!(run.plan.layers.iter().all(|l| l.carrier_norms.is_some()));
}

#[test]
fn declared_variants_run_as_declared() {
    let removed = OptForm {
        final_norm: false,
        ..with_config(json!({ "_remove_final_layer_norm": true }))
    };
    let unbiased = OptForm {
        biases: false,
        ..with_config(json!({ "enable_bias": false }))
    };
    let gelu = with_config(json!({ "activation_function": "gelu" }));
    #[rustfmt::skip]
    let cases = [
        (removed, Run { final_norm: false, ..Default::default() }),
        (unbiased, Run { biases: false, ..Default::default() }),
        (gelu, Run { act: gelu_exact, ..Default::default() }),
    ];
    for (form, declared) in cases {
        let run = encoded(|dir| miniature_opt_with(dir, form));
        run.assert_matches(&OPT_TOKENS, &forward(&run.model, &OPT_TOKENS, declared));
    }
}

/// A checkpoint silent on everything its class defaults runs those defaults.
#[test]
fn a_silent_config_runs_the_class_defaults() {
    let run = encoded(|dir| {
        let silent = json!({
            "_remove_final_layer_norm": null,
            "activation_function": null,
            "do_layer_norm_before": null,
            "word_embed_proj_dim": null,
        });
        miniature_opt_with(dir, with_config(silent))
    });
    let want = forward(&run.model, &OPT_TOKENS, Run::default());
    run.assert_matches(&OPT_TOKENS, &want);
}

#[test]
fn the_plan_states_where_the_position_table_starts() {
    let checkpoint = tempfile::tempdir().unwrap();
    miniature_opt(checkpoint.path());
    let system = plan_system(&named(checkpoint.path()));
    assert!(system.admissible, "{:?}", system.summary);
    let surface = system.graph.components[0].execution.as_ref().unwrap();
    assert_eq!(surface.norm.placement, Some(NormPlacement::PreOnly));
    assert_eq!(surface.norm.final_site, FinalNorm::Present);

    let plan = encoded(miniature_opt).plan;
    let position = plan.embedding.unwrap().position.unwrap();
    assert_eq!(
        position.encoding,
        InputPositionEncoding::LearnedAbsolute {
            max_positions: OPT_POSITIONS,
            row_offset: OPT_ROW_OFFSET,
        }
    );
    assert_eq!(
        position.table.shape,
        [OPT_POSITIONS + OPT_ROW_OFFSET, OPT_HIDDEN]
    );
}

/// The last position reads the table's last row, and the next is refused:
/// the bound counts positions, not stored rows.
#[test]
fn the_table_serves_its_declared_positions_and_no_more() {
    let run = encoded(miniature_opt);
    let tokens: Vec<u32> = (0..OPT_POSITIONS as u32).collect();
    run.assert_matches(&tokens, &forward(&run.model, &tokens, Run::default()));

    let backend = ProductionBackend::new();
    let mut session = run.session(&backend);
    for &token in &tokens {
        session.step(token).unwrap();
    }
    let err = session.step(1).err().expect("refused").to_string();
    assert!(
        err.contains(&format!(
            "the learned position table's {OPT_POSITIONS} rows"
        )),
        "{err}"
    );
}

#[test]
fn a_position_table_without_the_offset_rows_is_refused() {
    let err = refusal(|dir| {
        let form = OptForm {
            position_rows: OPT_POSITIONS,
            ..Default::default()
        };
        miniature_opt_with(dir, form)
    });
    assert!(err.contains("target.position_embedding/weight"), "{err}");
}

/// Each declaration this build has no operator for blocks the plan under
/// its own name.
#[test]
fn what_is_not_implemented_is_refused_by_name() {
    for (key, value) in [
        ("layer_norm_elementwise_affine", json!(false)),
        ("activation_function", json!("quick_gelu")),
    ] {
        let found = blockers(|dir| miniature_opt_with(dir, with_config(json!({ key: value }))));
        assert_eq!(found, [key], "{key}");
    }
}

/// A block switch that disagrees with the shipped norms does not close.
#[test]
fn a_final_norm_the_config_says_is_removed_is_refused() {
    let err = refusal(|dir| {
        miniature_opt_with(
            dir,
            with_config(json!({ "_remove_final_layer_norm": true })),
        )
    });
    assert!(err.contains("declares no final norm"), "{err}");
}

/// A table whose rows are not the declared count is refused when it is
/// loaded, not read from the wrong row.
#[test]
fn a_table_that_disagrees_with_its_declaration_is_refused_at_load() {
    let mut run = encoded(miniature_opt);
    let position = run.plan.embedding.as_mut().unwrap().position.as_mut();
    position.unwrap().encoding = InputPositionEncoding::LearnedAbsolute {
        max_positions: OPT_POSITIONS,
        row_offset: 0,
    };
    let backend = ProductionBackend::new();
    let loaded = PreparedOperands::load(&run.plan, &run.store, &backend, ExecutionSlice::Full);
    let err = loaded.err().unwrap().to_string();
    let words = format!("not the declared {OPT_POSITIONS} rows");
    assert!(err.contains(&words), "{err}");
}
