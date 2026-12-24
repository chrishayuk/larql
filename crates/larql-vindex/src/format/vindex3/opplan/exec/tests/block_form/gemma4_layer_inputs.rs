//! Gemma 4's per-layer input stream: looked up by token ahead of the stack,
//! and added to each layer's output before its scalar (GEMMA4-E4B-1, R4).

use super::super::device::LoopDevice;
use super::common::{assert_visible, max_abs_diff, Encoded, PARITY_TOLERANCE};
use super::gemma4_shared::{assert_ways_match, forward_with, run, Stream};
use super::records::{assert_chains, stepped, traversed};
use crate::format::vindex3::fixtures_gemma4_shared::*;
use crate::format::vindex3::opplan::exec::backend::WeightFormat;
use crate::format::vindex3::opplan::exec::device::DevicePlanBackend;
use crate::format::vindex3::opplan::exec::operands::{
    OperandEdit, OperandOverrides, OperandSource,
};
use crate::format::vindex3::opplan::exec::prepared::{ExecutionSlice, PreparedOperands};
use crate::format::vindex3::opplan::exec::reference::ReferenceBackend;
use crate::format::vindex3::opplan::exec::{execute_plan_streaming, Plane, ResumePoint};

const WIDTH: usize = 4;

fn form() -> SharedForm {
    SharedForm {
        stream: WIDTH,
        scaled: true,
        ..Default::default()
    }
}

/// Every layer computing its own rows, so a batch needs no provider.
fn unshared() -> Encoded<SharedMiniature> {
    run(SharedForm {
        readers: 0,
        ..form()
    })
}

fn prepared(run: &Encoded<SharedMiniature>) -> PreparedOperands {
    let slice = ExecutionSlice::Full;
    PreparedOperands::load(&run.plan, &run.store, &ReferenceBackend, slice).unwrap()
}

#[test]
fn every_layer_reads_its_slice_every_way_the_stack_runs() {
    let run = run(form());
    let want = forward_with(&run.model, &SOURCES, Stream::Declared);
    run.assert_matches(&SHARED_TOKENS, &want);
    // Each of these fits the shapes and answers fluently.
    for (mistake, stream) in [
        ("no stream at all", Stream::Skipped),
        ("the stream after the layer scalar", Stream::AfterScalar),
        ("the looked-up half alone", Stream::TableOnly),
        ("one slice for every layer", Stream::FirstSlice),
    ] {
        let wrong = forward_with(&run.model, &SOURCES, stream);
        assert_visible(mistake, &want, &wrong);
    }
}

#[test]
fn a_device_backend_reads_the_stream_too() {
    let run = run(form());
    let want = forward_with(&run.model, &SOURCES, Stream::Declared);
    let device = DevicePlanBackend::new(LoopDevice, "loop-device-stream", WeightFormat::F32);
    assert_ways_match(&run, &device, &device, &want);
}

#[cfg(all(feature = "gpu", target_os = "macos"))]
#[test]
fn metal_reads_the_stream_too() {
    let run = run(form());
    let want = forward_with(&run.model, &SOURCES, Stream::Declared);
    // One backend per load: Metal caches a weight's buffer by its address.
    let device = || {
        let metal = larql_compute_metal::MetalBackend::new().expect("a Metal device");
        DevicePlanBackend::new(metal, "metal-stream", WeightFormat::F32)
    };
    assert_ways_match(&run, &device(), &device(), &want);
}

/// The slices, against the implementation the older format runs.
#[test]
fn the_slices_match_the_older_implementation_on_the_same_weights() {
    let checkpoint = tempfile::tempdir().unwrap();
    miniature_gemma4_shared(checkpoint.path(), form());
    let weights = larql_models::load_model_dir(checkpoint.path()).unwrap();
    let run = run(form());
    let ops = prepared(&run);
    let rows: Vec<Vec<f32>> = SHARED_TOKENS
        .iter()
        .map(|&t| ops.embed_token(&run.plan, &ReferenceBackend, t, 0).unwrap())
        .collect();
    let embedded =
        ndarray::Array2::from_shape_vec((SHARED_TOKENS.len(), SHARED_HIDDEN), rows.concat())
            .unwrap();
    let older = larql_compute::forward::ple::precompute_per_layer_inputs(
        &weights,
        &embedded,
        &SHARED_TOKENS,
    );
    assert_eq!(older.len(), run.plan.layers.len());
    for (position, (&token, row)) in SHARED_TOKENS.iter().zip(&rows).enumerate() {
        let slices = ops.layer_inputs(&ReferenceBackend, token, row).unwrap();
        let older: Vec<f32> = older
            .iter()
            .flat_map(|l| l.row(position).to_vec())
            .collect();
        let drift = max_abs_diff(&older, &slices.unwrap());
        assert!(drift < PARITY_TOLERANCE, "position {position}: {drift}");
    }
}

/// The write is recorded without the stream's addition, which travels beside
/// it, so what a layer hands on can be rebuilt from one record.
#[test]
fn an_observer_can_rebuild_what_each_layer_hands_on() {
    let run = unshared();
    let records = stepped(&run, &SHARED_TOKENS);
    assert_chains(&records, run.plan.layers.len());
    assert_eq!(records.rows, traversed(&run, &SHARED_TOKENS));
}

#[test]
fn the_table_is_mapped_and_counted() {
    let run = run(form());
    let with = prepared(&run).mapped_residency();
    let table: usize = run
        .plan
        .layer_inputs
        .as_ref()
        .unwrap()
        .table
        .shape
        .iter()
        .product();
    assert_eq!(with.mapped_bytes, (table * size_of::<f32>()) as u64);
}

fn assert_tokenless(refused: String) {
    assert!(refused.contains("looked up by text token id"), "{refused}");
}

/// The stream is a function of the token id, so a position without one has no
/// right answer. None of these reaches a layer.
#[test]
fn a_position_without_a_token_id_is_refused() {
    let run = unshared();
    let mut session = run.session(&ReferenceBackend);
    let row = [0.25; SHARED_HIDDEN];
    assert_tokenless(session.step_embedding(&row).err().unwrap().to_string());
    // The refusal moved nothing: the session still answers.
    assert!(session.step(SHARED_TOKENS[0]).is_ok());

    let resume = ResumePoint {
        next_layer: 1,
        hidden: Plane::Rows(vec![row.to_vec()]),
    };
    let resumed = execute_plan_streaming(
        &run.plan,
        &run.store,
        &SHARED_TOKENS[..1],
        &ReferenceBackend,
        Some(resume),
        &mut |_| Ok(()),
    );
    assert_tokenless(resumed.err().unwrap().to_string());

    let range = ExecutionSlice::LayerRange { start: 1, end: 3 };
    let refused = PreparedOperands::load(&run.plan, &run.store, &ReferenceBackend, range);
    let refused = refused.err().unwrap().to_string();
    assert!(refused.contains("do not carry it"), "{refused}");
}

#[test]
fn an_edited_table_is_refused_rather_than_read_unedited() {
    let run = run(form());
    let table = &run.plan.layer_inputs.as_ref().unwrap().table;
    let mut edits = OperandOverrides::new();
    let edit = OperandEdit::Row {
        index: 0,
        values: vec![0.0; table.shape[1]],
    };
    edits.push(table, edit);
    let source = OperandSource::overlaid(&run.store, &edits);
    let slice = ExecutionSlice::Full;
    let refused = PreparedOperands::load(&run.plan, source, &ReferenceBackend, slice);
    let refused = refused.err().unwrap().to_string();
    assert!(refused.contains("carries an edit"), "{refused}");
}

/// A plan whose table disagrees with what is stored cannot be prepared.
#[test]
fn a_table_that_disagrees_with_its_segment_is_refused() {
    let run = run(form());
    let refusal = |shape: Vec<usize>| {
        let mut plan = run.plan.clone();
        plan.layer_inputs.as_mut().unwrap().table.shape = shape;
        PreparedOperands::load(&plan, &run.store, &ReferenceBackend, ExecutionSlice::Full)
            .err()
            .unwrap()
            .to_string()
    };
    let [rows, cols] = run.plan.layer_inputs.as_ref().unwrap().table.shape[..] else {
        panic!("the table is a matrix");
    };
    assert!(refusal(vec![rows * cols]).contains("not a stored matrix"));
    assert!(refusal(vec![7, cols]).contains("does not divide"));
    assert!(refusal(vec![rows, cols + 1]).contains("another width"));
}

#[test]
fn a_token_past_the_table_is_refused() {
    let run = run(form());
    let ops = prepared(&run);
    let embedded = [0.0; SHARED_HIDDEN];
    let refused = ops.layer_inputs(&ReferenceBackend, SHARED_VOCAB as u32, &embedded);
    let refused = refused.err().unwrap().to_string();
    assert!(
        refused.contains("outside the per-layer input table"),
        "{refused}"
    );
}
