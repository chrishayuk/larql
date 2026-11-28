//! V3-INTERVENE-3 (`docs/v3-intervene-3-source-value.md`) on the golden
//! plan: a GQA miniature (3 query heads over 1 KV head), so one value-row
//! change must reach every query head that reads the KV head (V1).
//! VP1 (no-op law, both backends), VP2's exactness terms, V5's local
//! QK invariance, V6's capture and V7's refusals and hash.

use std::collections::BTreeMap;

use super::decode::fixture;
use super::golden::{G_HEAD_DIM, G_KV_HEADS, G_LAYERS, G_Q_HEADS, G_TOKENS};
use crate::format::vindex3::opplan::exec::backend::PlanBackend;
use crate::format::vindex3::opplan::exec::decode::DecodeSession;
use crate::format::vindex3::opplan::exec::intervene::{
    vector_sha256, InterventionPlan, VectorProvenance,
};
use crate::format::vindex3::opplan::exec::intervene_heads::{
    HeadAddress, HeadIntervention, HeadInterventionPlan,
};
use crate::format::vindex3::opplan::exec::intervene_values::{
    ValueRowCapture, ValueRowIntervention, ValueRowKind,
};
use crate::format::vindex3::opplan::exec::kv::RowKvState;
use crate::format::vindex3::opplan::exec::observe::{AttentionHeadRecord, StepEvent, StepObserver};
use crate::format::vindex3::opplan::exec::prepared::{ExecutionSlice, PreparedOperands};
use crate::format::vindex3::opplan::exec::production::ProductionBackend;
use crate::format::vindex3::opplan::exec::reference::ReferenceBackend;

/// The value-row intervention's layer and source position. Layer 1 so a
/// layer below it exists for V5; source 1 so later positions within the
/// golden window (3) read it.
const LAYER: usize = 1;
const SOURCE: usize = 1;

/// One head record's `(source_start, weights, source_values)`.
type Recorded = (usize, Vec<f32>, Vec<Vec<f32>>);

/// Every head record of a run, keyed `(layer, head, position)`.
#[derive(Default)]
struct Heads {
    records: BTreeMap<(usize, usize, usize), Recorded>,
    value_events: Vec<(usize, usize, ValueRowKind)>,
    capture: Option<ValueRowCapture>,
}

impl StepObserver for Heads {
    fn event(&mut self, event: StepEvent) {
        if let StepEvent::ValueRowIntervened {
            layer,
            kv_head,
            kind,
        } = event
        {
            self.value_events.push((layer, kv_head, kind));
        }
    }

    fn wants_attention_heads(&self) -> bool {
        true
    }

    fn attention_head(&mut self, layer: usize, record: AttentionHeadRecord<'_>) {
        if let Some(capture) = self.capture.as_mut() {
            capture.observe(layer, &record);
        }
        self.records.insert(
            (layer, record.head, record.position),
            (
                record.source_start,
                record.weights.to_vec(),
                record.source_values.iter().map(|v| v.to_vec()).collect(),
            ),
        );
    }
}

struct Run {
    logits: Vec<Vec<f32>>,
    heads: Heads,
    value_fired: usize,
}

fn run<B: PlanBackend>(backend: &B, plan: &HeadInterventionPlan, capture: bool) -> Run {
    let (_c, component, store) = fixture();
    let ops = PreparedOperands::load(&component, &store, backend, ExecutionSlice::Full).unwrap();
    let mut kv = RowKvState::default();
    let mut session = DecodeSession::over_prepared(&component, &ops, backend, &mut kv).unwrap();
    let mut heads = Heads {
        capture: capture.then(|| ValueRowCapture::at([(LAYER, 0, SOURCE)])),
        ..Heads::default()
    };
    let mut logits = Vec::new();
    let mut value_fired = 0;
    for &token in G_TOKENS.iter() {
        let out = session
            .step_intervened(token, &mut heads, &InterventionPlan::none(), plan)
            .unwrap();
        value_fired += out.value_firings.len();
        logits.push(out.logits.unwrap());
    }
    Run {
        logits,
        heads,
        value_fired,
    }
}

fn literal(vector: Vec<f32>) -> ValueRowIntervention {
    let provenance = VectorProvenance::Literal {
        sha256: vector_sha256(&vector),
    };
    ValueRowIntervention::replace(LAYER, 0, [SOURCE], vector, provenance).unwrap()
}

fn with_row(row: ValueRowIntervention) -> HeadInterventionPlan {
    HeadInterventionPlan::none().with_value_row(row).unwrap()
}

/// VP1: an empty plan and `Replace` with the row's own captured value are
/// bit-identical to the unintervened run, on both CPU backends.
#[test]
fn the_no_op_law_holds_bit_for_bit_on_both_backends() {
    fn check<B: PlanBackend>(backend: &B) {
        let base = run(backend, &HeadInterventionPlan::none(), true);
        let capture = base.heads.capture.as_ref().unwrap();
        assert_eq!(capture.captured(), 1, "the source row was captured");
        let own = capture
            .intervention("base", (LAYER, 0, SOURCE), LAYER, 0, [SOURCE])
            .unwrap();
        assert!(matches!(
            own.provenance(),
            Some(VectorProvenance::CapturedValue { run_id, .. }) if run_id == "base"
        ));
        let noop = run(backend, &with_row(own), false);
        assert_eq!(noop.value_fired, 1, "the no-op still fires once");
        assert_eq!(
            base.logits,
            noop.logits,
            "{}: logits bit-identical",
            backend.name()
        );
        for (key, record) in &base.heads.records {
            assert_eq!(
                &noop.heads.records[key], record,
                "record {key:?} bit-identical"
            );
        }
    }
    check(&ReferenceBackend::new());
    check(&ProductionBackend::new());
}

/// VP2 + V5 on `Zero`: the source position reads its own row unchanged,
/// every later reader of the KV head — all three query heads — sees zeros
/// at the source, no weight at or below the layer moves, and nothing
/// before the source's own step changes.
#[test]
fn zero_changes_what_later_positions_read_and_not_where_they_look() {
    let backend = ReferenceBackend::new();
    let base = run(&backend, &HeadInterventionPlan::none(), false);
    let zero = ValueRowIntervention::zero(LAYER, 0, [SOURCE]).unwrap();
    assert_eq!(zero.kind(), ValueRowKind::Zero);
    let hit = run(&backend, &with_row(zero), false);
    assert_eq!(hit.value_fired, 1);
    assert_eq!(hit.heads.value_events, vec![(LAYER, 0, ValueRowKind::Zero)]);

    for position in 0..=SOURCE {
        assert_eq!(
            base.logits[position], hit.logits[position],
            "position {position}: nothing up to the source's own step changes"
        );
    }
    let mut readers = 0;
    for ((layer, head, position), (start, weights, values)) in &hit.heads.records {
        let (b_start, b_weights, b_values) = &base.heads.records[&(*layer, *head, *position)];
        assert_eq!(start, b_start);
        if *layer <= LAYER {
            assert_eq!(
                weights, b_weights,
                "V5: L{layer} H{head} P{position} weights"
            );
        }
        let reads_source = *layer == LAYER && *position > SOURCE && *start <= SOURCE;
        for (offset, (row, b_row)) in values.iter().zip(b_values).enumerate() {
            if reads_source && start + offset == SOURCE {
                assert_eq!(
                    row,
                    &vec![0.0; G_HEAD_DIM],
                    "H{head} P{position} reads zeros"
                );
                readers += 1;
            } else if *layer <= LAYER {
                assert_eq!(
                    row, b_row,
                    "L{layer} H{head} P{position} other rows unchanged"
                );
            }
        }
    }
    assert!(
        readers >= G_Q_HEADS,
        "every query head over the KV head read it"
    );
    assert_eq!(
        hit.heads.records[&(LAYER, 0, SOURCE)].2.last().unwrap(),
        base.heads.records[&(LAYER, 0, SOURCE)].2.last().unwrap(),
        "the source's own record keeps its own row (V1)"
    );
    assert_ne!(
        base.logits[SOURCE + 1],
        hit.logits[SOURCE + 1],
        "a later position's output moves"
    );
}

/// VP2 on `Replace`: later readers see exactly the declared row.
#[test]
fn replace_puts_exactly_the_declared_row_in_the_cache() {
    let row: Vec<f32> = (0..G_HEAD_DIM).map(|i| i as f32 + 0.5).collect();
    let hit = run(
        &ReferenceBackend::new(),
        &with_row(literal(row.clone())),
        false,
    );
    let (start, _, values) = &hit.heads.records[&(LAYER, 2, SOURCE + 1)];
    assert_eq!(values[SOURCE - start], row);
}

fn refusal(plan: HeadInterventionPlan) -> String {
    let (_c, component, store) = fixture();
    let backend = ReferenceBackend::new();
    let mut session = DecodeSession::new(
        &component,
        &store,
        &backend,
        Box::new(RowKvState::default()),
    )
    .unwrap();
    let mut heads = Heads::default();
    session
        .step_intervened(G_TOKENS[0], &mut heads, &InterventionPlan::none(), &plan)
        .expect_err("refused before the first token")
        .to_string()
}

/// V7: refusals before the first token, at construction or admission.
#[test]
fn refusals_name_what_is_wrong() {
    let off_kv = ValueRowIntervention::zero(LAYER, G_KV_HEADS, [SOURCE]).unwrap();
    assert!(refusal(with_row(off_kv)).contains("kv heads"));
    let off_layer = ValueRowIntervention::zero(G_LAYERS, 0, [SOURCE]).unwrap();
    assert!(refusal(with_row(off_layer)).contains("executes layers"));
    assert!(refusal(with_row(literal(vec![1.0; G_HEAD_DIM + 1]))).contains("width"));

    let empty = ValueRowIntervention::zero(LAYER, 0, []).unwrap_err();
    assert!(empty.to_string().contains("names no position"));
    let lie = VectorProvenance::Literal {
        sha256: "00".into(),
    };
    let bad = ValueRowIntervention::replace(LAYER, 0, [SOURCE], vec![1.0; G_HEAD_DIM], lie);
    assert!(bad
        .unwrap_err()
        .to_string()
        .contains("not the bytes declared"));
    let nan = vec![f32::NAN; G_HEAD_DIM];
    let provenance = VectorProvenance::Literal {
        sha256: vector_sha256(&nan),
    };
    let bad = ValueRowIntervention::replace(LAYER, 0, [SOURCE], nan, provenance);
    assert!(bad.unwrap_err().to_string().contains("non-finite"));
    let provenance = VectorProvenance::Literal {
        sha256: vector_sha256(&[]),
    };
    let bad = ValueRowIntervention::replace(LAYER, 0, [SOURCE], vec![], provenance);
    assert!(bad.unwrap_err().to_string().contains("empty"));

    let first = ValueRowIntervention::zero(LAYER, 0, [SOURCE, 3]).unwrap();
    let second = ValueRowIntervention::zero(LAYER, 0, [3]).unwrap();
    let overlap = with_row(first).with_value_row(second).unwrap_err();
    assert!(overlap.to_string().contains("share layer"));
}

/// V7: the hash, the counts, the unreached addresses and the kernel need.
#[test]
fn identity_and_receipt_terms() {
    let ctx = HeadIntervention::zero(HeadAddress::new(0, 0, [2]).unwrap());
    let ctx_only = HeadInterventionPlan::none().with(ctx).unwrap();
    assert!(ctx_only.needs_kernel());
    assert!(ctx_only.value_rows().is_none());
    let row = ValueRowIntervention::zero(LAYER, 0, [SOURCE, 99]).unwrap();
    assert_eq!((row.layer(), row.kv_head()), (LAYER, 0));
    assert_eq!(row.positions().collect::<Vec<_>>(), vec![SOURCE, 99]);
    let both = ctx_only.clone().with_value_row(row.clone()).unwrap();
    assert_ne!(ctx_only.declaration_sha256(), both.declaration_sha256());
    let values_only = with_row(row);
    assert!(!values_only.is_none() && !values_only.needs_kernel());
    assert!(values_only.declaration_sha256().is_some());
    assert_eq!(values_only.value_rows().declared(), 1);
    assert_eq!(values_only.value_rows().rows().len(), 1);
    assert_eq!(values_only.value_rows().unreached(5), vec![(LAYER, 0, 99)]);
    assert_eq!(ValueRowKind::Zero.name(), "zero");
    assert_eq!(ValueRowKind::Replace.name(), "replace");

    let capture = ValueRowCapture::at([(LAYER, 0, SOURCE)]);
    let missing = capture.intervention("donor", (LAYER, 0, SOURCE), LAYER, 0, [SOURCE]);
    assert!(missing
        .unwrap_err()
        .to_string()
        .contains("no value row was captured"));
}
