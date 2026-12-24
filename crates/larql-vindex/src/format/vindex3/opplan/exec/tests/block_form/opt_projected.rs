//! OPT-350M's form: a token table narrower than the stack, projected up
//! before the position row and down before the tied head.

use super::common::{assert_visible, encoded, refusal, Encoded};
use super::opt::{forward, with_config, Run};
use crate::format::vindex3::fixtures_opt::{
    miniature_opt_with, OptForm, OptMiniature, OPT_HIDDEN, OPT_TOKENS,
};
use crate::format::vindex3::knowledge::KnowledgeView;
use serde_json::json;

const NARROW: usize = OPT_HIDDEN / 2;

/// The 350M checkpoint's declarations, at the miniature's size.
fn narrow() -> OptForm {
    OptForm {
        token_width: NARROW,
        projections: true,
        final_norm: false,
        ..with_config(json!({
            "do_layer_norm_before": false,
            "word_embed_proj_dim": NARROW,
        }))
    }
}

fn run() -> Encoded<OptMiniature> {
    encoded(|dir| miniature_opt_with(dir, narrow()))
}

const DECLARED: Run = Run {
    norms_before: false,
    final_norm: false,
    ..Run::DECLARED
};

fn transposed(m: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    (0..cols)
        .flat_map(|c| (0..rows).map(move |r| m[r * cols + c]))
        .collect()
}

#[test]
fn both_projections_run_and_neither_stands_in_for_the_other() {
    let mut run = run();
    let want = forward(&run.model, &OPT_TOKENS, DECLARED);
    run.assert_matches(&OPT_TOKENS, &want);

    // Reading one matrix, transposed, for both sides is the mistake the
    // shapes would allow.
    let (up, down) = (run.model.project_in.clone(), run.model.project_out.clone());
    run.model.project_in = transposed(&down, NARROW, OPT_HIDDEN);
    let wrong = forward(&run.model, &OPT_TOKENS, DECLARED);
    assert_visible("project_out for project_in", &want, &wrong);
    run.model.project_in = up.clone();
    run.model.project_out = transposed(&up, OPT_HIDDEN, NARROW);
    let wrong = forward(&run.model, &OPT_TOKENS, DECLARED);
    assert_visible("project_in for project_out", &want, &wrong);
}

#[test]
fn the_plan_states_both_widths() {
    let run = run();
    let embedding = run.plan.embedding.as_ref().unwrap();
    assert_eq!(embedding.table_width(), NARROW);
    assert_eq!(embedding.stream_width(), OPT_HIDDEN);
    let output = run.plan.output.as_ref().unwrap();
    assert_eq!(output.projection.shape[1], NARROW);
    assert_eq!(
        output.input_projection.as_ref().unwrap().shape,
        [NARROW, OPT_HIDDEN]
    );
}

/// A declaration and its operands come together or not at all.
#[test]
fn a_declaration_without_its_projections_is_refused_and_the_reverse() {
    let missing = refusal(|dir| {
        let form = OptForm {
            projections: false,
            ..narrow()
        };
        miniature_opt_with(dir, form)
    });
    assert!(
        missing.contains("owns no input_projection object"),
        "{missing}"
    );
    let undeclared = refusal(|dir| {
        let form = OptForm {
            projections: true,
            ..Default::default()
        };
        miniature_opt_with(dir, form)
    });
    assert!(
        undeclared.contains("declares no token width of its own"),
        "{undeclared}"
    );
}

/// WALK and DESCRIBE compare tokens with features directly, which a
/// projection between them makes meaningless.
#[test]
fn the_browse_roles_are_refused_by_name() {
    let run = run();
    let tokenizer = crate::tokenizers::Tokenizer::new(
        crate::tokenizers::models::wordlevel::WordLevel::default(),
    );
    let err = KnowledgeView::from_plan(&run.plan, &run.store, &tokenizer)
        .err()
        .expect("refused")
        .to_string();
    assert!(err.contains("projected to the stack's width"), "{err}");
}
