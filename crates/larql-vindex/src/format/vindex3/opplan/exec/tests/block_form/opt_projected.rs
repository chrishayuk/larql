//! OPT-350M's form: a token table narrower than the stack, projected up
//! before the position row and down before the tied head.

use super::common::{assert_visible, encoded, refusal, Encoded};
use super::opt::{forward, with_config, Run};
use crate::format::vindex3::fixtures_opt::{
    miniature_opt_with, OptForm, OptMiniature, OPT_HIDDEN, OPT_INNER, OPT_TOKENS, OPT_VOCAB,
};
use crate::format::vindex3::knowledge::KnowledgeView;
use crate::format::vindex3::opplan::exec::execute_plan;
use crate::format::vindex3::opplan::exec::reference::ReferenceBackend;
use serde_json::json;

const NARROW: usize = OPT_HIDDEN / 2;
const BROWSE_TOLERANCE: f32 = 1e-4;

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

/// WALK and DESCRIBE meet a token where the stack does: through
/// `project_in` as a query, through `project_out` as a promoted word.
#[test]
fn the_browse_view_reads_each_side_through_its_own_projection() {
    let run = run();
    let words = (0..OPT_VOCAB as u32).map(|id| (format!("w{id}"), id));
    let model = crate::tokenizers::models::wordlevel::WordLevel::builder()
        .vocab(words.collect())
        .unk_token("w0".to_string())
        .build()
        .unwrap();
    let tokenizer = crate::tokenizers::Tokenizer::new(model);
    let view = KnowledgeView::from_plan(&run.plan, &run.store, &tokenizer).unwrap();
    assert_eq!(view.hidden_size(), OPT_HIDDEN);

    let m = &run.model;
    let row = |token: usize| &m.embed_tokens[token * NARROW..][..NARROW];
    let (embedding, scale) = view.embedding();
    assert_eq!(scale, 1.0);
    for hidden in 0..OPT_HIDDEN {
        let up = &m.project_in[hidden * NARROW..][..NARROW];
        let want: f32 = up.iter().zip(row(3)).map(|(a, b)| a * b).sum();
        assert!((embedding[[3, hidden]] - want).abs() < BROWSE_TOLERANCE);
    }

    // Feature 0's output, read out as the head reads the stack.
    let feature: Vec<f32> = (0..OPT_HIDDEN)
        .map(|h| m.layers[0].fc2_w[h * OPT_INNER])
        .collect();
    let narrow: Vec<f32> = (0..NARROW)
        .map(|w| {
            let down = &m.project_out[w * OPT_HIDDEN..][..OPT_HIDDEN];
            down.iter().zip(&feature).map(|(a, b)| a * b).sum()
        })
        .collect();
    let logit = |token: usize| -> f32 { row(token).iter().zip(&narrow).map(|(a, b)| a * b).sum() };
    let best = (0..OPT_VOCAB)
        .max_by(|a, b| logit(*a).total_cmp(&logit(*b)))
        .unwrap();
    let meta = view.feature_meta(0, 0).unwrap();
    assert_eq!(meta.top_token_id, best as u32);
}

/// A projection reads one width and writes the other, so its operand is a
/// matrix or the plan is refused.
#[test]
fn a_projection_that_is_not_a_matrix_is_refused() {
    let mut run = run();
    let embedding = run.plan.embedding.as_mut().unwrap();
    embedding.projection.as_mut().unwrap().shape = vec![OPT_HIDDEN, NARROW, 1];
    let refused = execute_plan(&run.plan, &run.store, &OPT_TOKENS, &ReferenceBackend).unwrap_err();
    assert!(
        refused.to_string().contains("must be a matrix"),
        "{refused}"
    );
}

/// What the image holds includes the two matrices, widened like the other
/// operands outside the layers.
#[test]
fn the_residency_census_counts_both_projections() {
    let glue = |run: &Encoded<OptMiniature>| {
        run.session(&ReferenceBackend)
            .residency_census()
            .glue
            .widened_f32
    };
    let level = encoded(|dir| {
        let form = OptForm {
            token_width: OPT_HIDDEN,
            projections: false,
            final_norm: false,
            ..with_config(json!({
                "do_layer_norm_before": false,
                "word_embed_proj_dim": OPT_HIDDEN,
            }))
        };
        miniature_opt_with(dir, form)
    });
    let both = 2 * NARROW * OPT_HIDDEN * std::mem::size_of::<f32>();
    assert_eq!(glue(&run()), glue(&level) + both);
}
