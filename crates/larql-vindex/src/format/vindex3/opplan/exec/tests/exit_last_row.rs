//! The final layer's unread rows are skipped, and nothing else changes.
//!
//! `prefill_prepared` asks for the last position's logits and the
//! continuation state, so its traversal stops the final layer's earlier
//! rows once their K/V is stored. `prefill_prepared_observed` runs every
//! row: it is the same traversal in the same binary, and the control.
//! Every comparison here is of BITS: the logits, the stored rows, and
//! the logits of decode steps taken on top of each state.

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::hybrid_traversal_fixture::hybrid;
use crate::error::VindexError;
use crate::format::vindex3::encode::encode_system;
use crate::format::vindex3::fixtures::{dense_f32_model, miniature_glimmer};
use crate::format::vindex3::fixtures_gpt2::miniature_gpt2;
use crate::format::vindex3::fixtures_gpt_neo::miniature_gpt_neo;
use crate::format::vindex3::fixtures_hyper_connection::hyper_connected_llama;
use crate::format::vindex3::fixtures_qwen::miniature_qwen2_moe;
use crate::format::vindex3::fixtures_routed::miniature_routed;
use crate::format::vindex3::inspect::inspect_container;
use crate::format::vindex3::opplan::exec::backend::{
    AttentionCall, AttentionOut, AttentionStepCall, AttentionStepOut, FfnCall, NormCall,
    PlanBackend, ProjectCall, RoutedFfnCall, WeightSlice,
};
use crate::format::vindex3::opplan::exec::decode::DecodeSession;
use crate::format::vindex3::opplan::exec::exit_demand::{keep_last, ExitDemand};
use crate::format::vindex3::opplan::exec::kv::{KvState, RowKvState};
use crate::format::vindex3::opplan::exec::lowering::LoweringIdentity;
use crate::format::vindex3::opplan::exec::operands::OperandStore;
use crate::format::vindex3::opplan::exec::prepared::{ExecutionSlice, PreparedOperands};
use crate::format::vindex3::opplan::exec::production::ProductionBackend;
use crate::format::vindex3::opplan::exec::reference::ReferenceBackend;
use crate::format::vindex3::opplan::exec::routing_trace;
use crate::format::vindex3::opplan::exec::{
    prefill_prepared, prefill_prepared_observed, Plane, PlaneEvent,
};
use crate::format::vindex3::opplan::{plan_component_ops, ComponentOpPlan};

/// Prompt lengths: one row (nothing to skip), two (one skipped), and more.
const LENGTHS: [usize; 4] = [1, 2, 3, 6];
/// Tokens decoded on top of each prefill.
const FOLLOW_ON: [u32; 3] = [2, 1, 3];
const PROMPT: [u32; 6] = [1, 3, 2, 4, 1, 2];

/// Rows of values, as bits.
type Bits = Vec<Vec<u32>>;
/// What an observed prefill delivers its events to.
type Sink<'s> = &'s mut dyn FnMut(PlaneEvent) -> Result<(), VindexError>;
type Fixture = (tempfile::TempDir, ComponentOpPlan, OperandStore);

fn encoded(write: impl Fn(&Path)) -> Fixture {
    let source = tempfile::tempdir().unwrap();
    write(source.path());
    let inventory = larql_models::inventory::build_inventory(source.path()).unwrap();
    let container = tempfile::tempdir().unwrap();
    encode_system(&[("target".to_string(), inventory)], container.path()).unwrap();
    let inspection = inspect_container(container.path(), false).unwrap();
    let outcome = plan_component_ops(&inspection, container.path(), "target").unwrap();
    assert!(outcome.closed(), "defects: {:?}", outcome.defects);
    let store = OperandStore::open(container.path(), &inspection).unwrap();
    (container, outcome.plan.unwrap(), store)
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// Everything a prefill leaves behind, as bits.
#[derive(Debug, PartialEq)]
struct Outcome {
    logits: Bits,
    /// Each softmax layer's stored keys and values.
    rows: Vec<(Bits, Bits)>,
    decoded: Bits,
    position: usize,
}

/// Prefill `chunks` in order, then decode [`FOLLOW_ON`] on the same state.
fn outcome<B: PlanBackend>(
    (_, plan, store): &Fixture,
    backend: &B,
    chunks: &[&[u32]],
    every_row: bool,
) -> Outcome {
    let ops = PreparedOperands::load(plan, store, backend, ExecutionSlice::Full).unwrap();
    let mut kv = RowKvState::default();
    let logits = chunks
        .iter()
        .map(|tokens| {
            let out = if every_row {
                let sink = &mut |_: PlaneEvent| Ok(());
                prefill_prepared_observed(plan, &ops, tokens, backend, &mut kv, sink)
            } else {
                prefill_prepared(plan, &ops, tokens, backend, &mut kv)
            };
            bits(&out.unwrap().logits.unwrap())
        })
        .collect();
    let position = kv.position();
    let rows = (0..plan.layers.len())
        .filter(|&layer| plan.layers[layer].attention.softmax().is_some())
        .map(|layer| {
            let (keys, values) = kv.rows(layer).to_owned_rows();
            let as_bits = |rows: Vec<Vec<f32>>| rows.iter().map(|r| bits(r)).collect();
            (as_bits(keys), as_bits(values))
        })
        .collect();
    let mut session = DecodeSession::with_kv_state(plan, store, backend, &mut kv).unwrap();
    let decoded = FOLLOW_ON
        .iter()
        .map(|&token| bits(&session.step(token).unwrap().logits.unwrap()))
        .collect();
    Outcome {
        logits,
        rows,
        decoded,
        position,
    }
}

fn assert_identical<B: PlanBackend>(name: &str, fixture: &Fixture, backend: &B) {
    for length in LENGTHS {
        let whole: [&[u32]; 1] = [&PROMPT[..length]];
        let skipped = outcome(fixture, backend, &whole, false);
        assert_eq!(skipped.position, length);
        assert_eq!(
            skipped,
            outcome(fixture, backend, &whole, true),
            "{name} on {}: a {length}-token prefill changed",
            backend.name()
        );
    }
    // A second chunk extends a populated provider: the per-position path.
    let (head, tail) = PROMPT.split_at(2);
    assert_eq!(
        outcome(fixture, backend, &[head, tail], false),
        outcome(fixture, backend, &[head, tail], true),
        "{name} on {}: a chunked prefill changed",
        backend.name()
    );
}

fn assert_identical_on_both(name: &str, fixture: &Fixture) {
    assert_identical(name, fixture, &ReferenceBackend::new());
    assert_identical(name, fixture, &ProductionBackend::new());
}

#[test]
fn dense_stacks_are_bit_identical() {
    assert_identical_on_both("dense", &encoded(dense_f32_model));
    assert_identical_on_both("gpt2", &encoded(|dir| drop(miniature_gpt2(dir))));
    assert_identical_on_both("gpt-neo", &encoded(|dir| drop(miniature_gpt_neo(dir))));
    assert_identical_on_both("glimmer", &encoded(miniature_glimmer));
    assert_identical_on_both(
        "gemma4",
        &encoded(|dir| super::gemma4::miniature_gemma4(dir, None)),
    );
}

#[test]
fn routed_stacks_are_bit_identical() {
    assert_identical_on_both("routed", &encoded(miniature_routed));
    assert_identical_on_both("qwen2-moe", &encoded(miniature_qwen2_moe));
}

/// A recurrence consumes every row; only its unread residuals are skipped.
#[test]
fn a_hybrid_recurrent_stack_is_bit_identical() {
    assert_identical("hybrid", &hybrid(), &ReferenceBackend::new());
}

/// A bundle leaves the stack through its own reduction: never trimmed.
#[test]
fn a_hyper_connected_stack_is_bit_identical() {
    assert_identical(
        "hyper-connected",
        &encoded(hyper_connected_llama),
        &ReferenceBackend::new(),
    );
}

/// `step_many` returns the last position's logits only, so it skips the
/// same rows; `step_many_logits` reads every row and is its control.
#[test]
fn step_many_agrees_with_the_per_position_exits() {
    let (_container, plan, store) = encoded(|dir| drop(miniature_gpt2(dir)));
    let backend = ProductionBackend::new();
    let run = |every_row: bool| {
        let state = Box::new(RowKvState::default());
        let mut session = DecodeSession::new(&plan, &store, &backend, state).unwrap();
        session.step(PROMPT[0]).unwrap();
        let last = if every_row {
            session.step_many_logits(&PROMPT[1..]).unwrap().pop()
        } else {
            session.step_many(&PROMPT[1..]).unwrap().logits
        };
        let after = session.step(FOLLOW_ON[0]).unwrap().logits.unwrap();
        (bits(&last.unwrap()), bits(&after))
    };
    assert_eq!(run(false), run(true));
}

/// Reference arithmetic that counts what it is asked to do.
#[derive(Default)]
struct Counting {
    inner: ReferenceBackend,
    ffn_rows: AtomicUsize,
    batched: AtomicUsize,
    last_row_only: AtomicUsize,
}

impl PlanBackend for Counting {
    fn name(&self) -> &str {
        "counting"
    }
    fn identity(&self) -> LoweringIdentity {
        LoweringIdentity::new("test-counting-exit-rows", 1)
    }
    fn embed(&self, table: &[f32], hidden: usize, token: u32, scale: Option<f32>) -> Vec<f32> {
        self.inner.embed(table, hidden, token, scale)
    }
    fn norm(&self, call: NormCall<'_>) -> Vec<f32> {
        self.inner.norm(call)
    }
    fn project(&self, call: ProjectCall<'_>) -> Result<Vec<f32>, VindexError> {
        self.inner.project(call)
    }
    fn attention(&self, call: AttentionCall<'_>) -> Result<AttentionOut, VindexError> {
        self.batched.fetch_add(1, Ordering::Relaxed);
        self.inner.attention(call)
    }
    fn attention_last_row(&self, call: AttentionCall<'_>) -> Result<AttentionOut, VindexError> {
        self.last_row_only.fetch_add(1, Ordering::Relaxed);
        self.inner.attention_last_row(call)
    }
    fn attention_step(&self, step: AttentionStepCall<'_>) -> Result<AttentionStepOut, VindexError> {
        self.inner.attention_step(step)
    }
    fn ffn(&self, call: FfnCall<'_>) -> Result<Vec<f32>, VindexError> {
        self.ffn_rows.fetch_add(1, Ordering::Relaxed);
        self.inner.ffn(call)
    }
    fn routed_ffn(&self, call: RoutedFfnCall<'_>) -> Result<Vec<f32>, VindexError> {
        self.inner.routed_ffn(call)
    }
    fn output_head(
        &self,
        projection: WeightSlice<'_>,
        vocab: usize,
        hidden: usize,
        x: &[f32],
        multiplier: Option<f64>,
        softcapping: Option<f32>,
    ) -> Result<Vec<f32>, VindexError> {
        self.inner
            .output_head(projection, vocab, hidden, x, multiplier, softcapping)
    }
    fn residual_add(&self, acc: &mut [f32], delta: &[f32]) {
        self.inner.residual_add(acc, delta)
    }
}

/// A routing capture is process-wide, and an open one keeps every row: the
/// tests that count skipped rows or open a capture take turns.
static ROUTING_CAPTURE: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// The work really is skipped, in the final layer only, and an observed
/// prefill of the same prompt skips none of it and reports every row.
#[test]
fn only_the_final_layers_unread_rows_are_skipped() {
    let _turn = ROUTING_CAPTURE.lock().unwrap_or_else(|e| e.into_inner());
    let (_container, plan, store) = encoded(dense_f32_model);
    let (layers, length) = (plan.layers.len(), PROMPT.len());
    assert!(
        layers > 1,
        "the fixture must have a layer that is not final"
    );
    let run = |sink: Option<Sink<'_>>| {
        let backend = Counting::default();
        let ops = PreparedOperands::load(&plan, &store, &backend, ExecutionSlice::Full).unwrap();
        let mut kv = RowKvState::default();
        match sink {
            Some(sink) => {
                prefill_prepared_observed(&plan, &ops, &PROMPT, &backend, &mut kv, sink).unwrap()
            }
            None => prefill_prepared(&plan, &ops, &PROMPT, &backend, &mut kv).unwrap(),
        };
        let count = |c: &AtomicUsize| c.load(Ordering::Relaxed);
        (
            count(&backend.ffn_rows),
            count(&backend.batched),
            count(&backend.last_row_only),
        )
    };
    assert_eq!(run(None), ((layers - 1) * length + 1, layers - 1, 1));

    let mut seen = Vec::new();
    let observed = run(Some(&mut |event| {
        if let PlaneEvent::Layer { trace, .. } = event {
            seen.push(trace.post_layer.positions());
        }
        Ok(())
    }));
    assert_eq!(observed, (layers * length, layers, 0));
    assert_eq!(seen, vec![length; layers]);
}

/// A runtime owns its backend behind an `Arc`. The handle must pass the
/// last-row request on: its trait default computes every row and drops the
/// unread ones, which is the same answer without the saving.
#[test]
fn a_shared_handle_passes_the_last_row_request_on() {
    let _turn = ROUTING_CAPTURE.lock().unwrap_or_else(|e| e.into_inner());
    let (_container, plan, store) = encoded(dense_f32_model);
    let backend = std::sync::Arc::new(Counting::default());
    let ops = PreparedOperands::load(&plan, &store, &backend, ExecutionSlice::Full).unwrap();
    let mut kv = RowKvState::default();
    prefill_prepared(&plan, &ops, &PROMPT, &backend, &mut kv).unwrap();
    assert_eq!(backend.last_row_only.load(Ordering::Relaxed), 1);
    assert_eq!(
        backend.batched.load(Ordering::Relaxed),
        plan.layers.len() - 1
    );
}

#[test]
fn only_a_final_single_stream_plane_stops_at_its_last_row() {
    let _turn = ROUTING_CAPTURE.lock().unwrap_or_else(|e| e.into_inner());
    let rows = Plane::Rows(vec![vec![0.0]; 2]);
    assert!(ExitDemand::LastRow.stops_at_last_row(true, &rows));
    assert!(!ExitDemand::LastRow.stops_at_last_row(false, &rows));
    assert!(!ExitDemand::EveryRow.stops_at_last_row(true, &rows));
    routing_trace::start_capture();
    let observed = ExitDemand::LastRow.stops_at_last_row(true, &rows);
    routing_trace::take_capture();
    assert!(!observed, "an open routing capture reads every routed row");
    let bundles = Plane::Bundles(Vec::new());
    assert!(!ExitDemand::LastRow.stops_at_last_row(true, &bundles));
}

#[test]
fn keep_last_leaves_one_row_or_none() {
    for (length, expected) in [(0, vec![]), (1, vec![0]), (4, vec![3])] {
        let mut rows: Vec<usize> = (0..length).collect();
        keep_last(&mut rows);
        assert_eq!(rows, expected);
    }
}
