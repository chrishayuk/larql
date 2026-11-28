//! V3-INTERVENE-3/4 (`docs/v3-intervene-3-source-value.md`,
//! `docs/v3-intervene-4-source-key.md`) on the golden plan: a GQA
//! miniature (3 query heads over 1 KV head), so one cache-row change must
//! reach every query head that reads the KV head.
//! VP1/KP1 (no-op law, both backends, both rows), VP2/KP2's exactness and
//! locality terms (V5, K4), capture, refusals (V7, K3, K6) and the hash.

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
use crate::format::vindex3::opplan::exec::intervene_rows::{
    CacheRow, CacheRowCapture, CacheRowIntervention, CacheRowKind,
};
use crate::format::vindex3::opplan::exec::kv::RowKvState;
use crate::format::vindex3::opplan::exec::observe::{AttentionHeadRecord, StepEvent, StepObserver};
use crate::format::vindex3::opplan::exec::prepared::{ExecutionSlice, PreparedOperands};
use crate::format::vindex3::opplan::exec::production::ProductionBackend;
use crate::format::vindex3::opplan::exec::reference::ReferenceBackend;

/// The intervention's layer and source position. Layer 1 so a layer below
/// it exists for V5/K4; source 1 so later positions within the golden
/// window (3) read it.
const LAYER: usize = 1;
const SOURCE: usize = 1;

/// One head record's source start, weights, source V rows and source K rows.
struct Recorded {
    start: usize,
    weights: Vec<f32>,
    values: Vec<Vec<f32>>,
    keys: Vec<Vec<f32>>,
}

/// Every head record of a run, keyed `(layer, head, position)`.
#[derive(Default)]
struct Heads {
    records: BTreeMap<(usize, usize, usize), Recorded>,
    events: Vec<(CacheRow, usize, usize, CacheRowKind)>,
    capture: Option<CacheRowCapture>,
}

impl StepObserver for Heads {
    fn event(&mut self, event: StepEvent) {
        if let StepEvent::CacheRowIntervened {
            row,
            layer,
            kv_head,
            kind,
        } = event
        {
            self.events.push((row, layer, kv_head, kind));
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
            Recorded {
                start: record.source_start,
                weights: record.weights.to_vec(),
                values: record.source_values.iter().map(|v| v.to_vec()).collect(),
                keys: record.source_keys.iter().map(|v| v.to_vec()).collect(),
            },
        );
    }
}

struct Run {
    logits: Vec<Vec<f32>>,
    heads: Heads,
    fired: usize,
}

fn run<B: PlanBackend>(backend: &B, plan: &HeadInterventionPlan, capture: bool) -> Run {
    let (_c, component, store) = fixture();
    let ops = PreparedOperands::load(&component, &store, backend, ExecutionSlice::Full).unwrap();
    let mut kv = RowKvState::default();
    let mut session = DecodeSession::over_prepared(&component, &ops, backend, &mut kv).unwrap();
    let mut heads = Heads {
        capture: capture.then(|| {
            CacheRowCapture::at([
                (CacheRow::Value, LAYER, 0, SOURCE),
                (CacheRow::Key, LAYER, 0, SOURCE),
            ])
        }),
        ..Heads::default()
    };
    let mut logits = Vec::new();
    let mut fired = 0;
    for &token in G_TOKENS.iter() {
        let out = session
            .step_intervened(token, &mut heads, &InterventionPlan::none(), plan)
            .unwrap();
        fired += out.cache_row_firings.len();
        logits.push(out.logits.unwrap());
    }
    Run {
        logits,
        heads,
        fired,
    }
}

fn literal(row: CacheRow, vector: Vec<f32>) -> CacheRowIntervention {
    let provenance = VectorProvenance::Literal {
        sha256: vector_sha256(&vector),
    };
    CacheRowIntervention::replace(row, LAYER, 0, [SOURCE], vector, provenance).unwrap()
}

fn with_row(row: CacheRowIntervention) -> HeadInterventionPlan {
    HeadInterventionPlan::none().with_cache_row(row).unwrap()
}

/// VP1/KP1: `Replace` with a row's own captured value, for the V row and
/// for the K row, is bit-identical to the unintervened run, on both CPU
/// backends.
#[test]
fn the_no_op_law_holds_bit_for_bit_for_both_rows_on_both_backends() {
    fn check<B: PlanBackend>(backend: &B) {
        let base = run(backend, &HeadInterventionPlan::none(), true);
        let capture = base.heads.capture.as_ref().unwrap();
        assert_eq!(capture.captured(), 2, "both source rows were captured");
        for row in [CacheRow::Value, CacheRow::Key] {
            let own = capture
                .intervention("base", (row, LAYER, 0, SOURCE), LAYER, 0, [SOURCE])
                .unwrap();
            assert_eq!(own.row(), row);
            assert!(matches!(
                own.provenance(),
                Some(VectorProvenance::CapturedCacheRow { run_id, row: r, .. })
                    if run_id == "base" && *r == row
            ));
            let noop = run(backend, &with_row(own), false);
            assert_eq!(noop.fired, 1, "the no-op still fires once");
            assert_eq!(
                base.logits,
                noop.logits,
                "{} {}: logits",
                backend.name(),
                row.name()
            );
            for (key, record) in &base.heads.records {
                let other = &noop.heads.records[key];
                assert_eq!(other.weights, record.weights, "{key:?} weights");
                assert_eq!(other.values, record.values, "{key:?} values");
                assert_eq!(other.keys, record.keys, "{key:?} keys");
            }
        }
    }
    check(&ReferenceBackend::new());
    check(&ProductionBackend::new());
}

/// The source-position reads and the later in-window readers of LAYER's
/// KV head, compared against the baseline. `changed` is the row the
/// intervention touched.
fn assert_locality(base: &Run, hit: &Run, changed: CacheRow) {
    for position in 0..=SOURCE {
        assert_eq!(
            base.logits[position], hit.logits[position],
            "P{position} unchanged"
        );
    }
    let mut readers = 0;
    for ((layer, head, position), r) in &hit.heads.records {
        let b = &base.heads.records[&(*layer, *head, *position)];
        assert_eq!(r.start, b.start);
        let reads_source = *layer == LAYER && *position > SOURCE && r.start <= SOURCE;
        if *layer < LAYER || (*layer == LAYER && !reads_source) {
            assert_eq!(r.weights, b.weights, "L{layer} H{head} P{position} weights");
        }
        if *layer > LAYER {
            continue;
        }
        for offset in 0..r.values.len() {
            let at_source = reads_source && r.start + offset == SOURCE;
            let (touched, untouched, b_touched, b_untouched) = match changed {
                CacheRow::Value => (&r.values, &r.keys, &b.values, &b.keys),
                CacheRow::Key => (&r.keys, &r.values, &b.keys, &b.values),
            };
            assert_eq!(untouched[offset], b_untouched[offset], "untouched row");
            if at_source {
                assert_eq!(
                    touched[offset],
                    vec![0.0; G_HEAD_DIM],
                    "H{head} P{position}"
                );
                readers += 1;
            } else {
                assert_eq!(touched[offset], b_touched[offset], "other rows unchanged");
            }
        }
    }
    assert!(
        readers >= G_Q_HEADS,
        "every query head over the KV head read it"
    );
}

/// VP2 + V5: a zeroed V row reaches every later reader; no weight at or
/// below the layer moves; every K row is as computed.
#[test]
fn zero_value_changes_what_later_positions_read_and_not_where_they_look() {
    let backend = ReferenceBackend::new();
    let base = run(&backend, &HeadInterventionPlan::none(), false);
    let zero = CacheRowIntervention::zero(CacheRow::Value, LAYER, 0, [SOURCE]).unwrap();
    assert_eq!(zero.kind(), CacheRowKind::Zero);
    let hit = run(&backend, &with_row(zero), false);
    assert_eq!(
        hit.heads.events,
        vec![(CacheRow::Value, LAYER, 0, CacheRowKind::Zero)]
    );
    assert_locality(&base, &hit, CacheRow::Value);
    for ((layer, head, position), r) in &hit.heads.records {
        if *layer <= LAYER {
            let b = &base.heads.records[&(*layer, *head, *position)];
            assert_eq!(r.weights, b.weights, "V5: L{layer} H{head} P{position}");
        }
    }
    assert_ne!(base.logits[SOURCE + 1], hit.logits[SOURCE + 1]);
}

/// KP2 + K4: a zeroed K row reaches every later reader and moves their
/// weights, while every V row at the layer is as computed.
#[test]
fn zero_key_changes_where_later_positions_look_and_not_what_they_read() {
    let backend = ReferenceBackend::new();
    let base = run(&backend, &HeadInterventionPlan::none(), false);
    let zero = CacheRowIntervention::zero(CacheRow::Key, LAYER, 0, [SOURCE]).unwrap();
    let hit = run(&backend, &with_row(zero), false);
    assert_eq!(
        hit.heads.events,
        vec![(CacheRow::Key, LAYER, 0, CacheRowKind::Zero)]
    );
    assert_locality(&base, &hit, CacheRow::Key);
    let moved = (0..G_Q_HEADS).any(|h| {
        hit.heads.records[&(LAYER, h, SOURCE + 1)].weights
            != base.heads.records[&(LAYER, h, SOURCE + 1)].weights
    });
    assert!(moved, "a later reader's weights move");
}

/// VP2 on `Replace`: later readers see exactly the declared row.
#[test]
fn replace_puts_exactly_the_declared_row_in_the_cache() {
    let row: Vec<f32> = (0..G_HEAD_DIM).map(|i| i as f32 + 0.5).collect();
    for which in [CacheRow::Value, CacheRow::Key] {
        let hit = run(
            &ReferenceBackend::new(),
            &with_row(literal(which, row.clone())),
            false,
        );
        let r = &hit.heads.records[&(LAYER, 2, SOURCE + 1)];
        let rows = if which == CacheRow::Value {
            &r.values
        } else {
            &r.keys
        };
        assert_eq!(rows[SOURCE - r.start], row, "{}", which.name());
    }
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

fn captured(row: CacheRow, position: usize) -> (Vec<f32>, VectorProvenance) {
    let vector = vec![1.0; G_HEAD_DIM];
    let provenance = VectorProvenance::CapturedCacheRow {
        row,
        run_id: "donor".into(),
        layer: LAYER,
        kv_head: 0,
        position,
        sha256: vector_sha256(&vector),
    };
    (vector, provenance)
}

/// V7/K3/K6: refusals before the first token, at construction or admission.
#[test]
fn refusals_name_what_is_wrong() {
    let v = CacheRow::Value;
    let off_kv = CacheRowIntervention::zero(v, LAYER, G_KV_HEADS, [SOURCE]).unwrap();
    assert!(refusal(with_row(off_kv)).contains("kv heads"));
    let off_layer = CacheRowIntervention::zero(CacheRow::Key, G_LAYERS, 0, [SOURCE]).unwrap();
    assert!(refusal(with_row(off_layer)).contains("executes layers"));
    assert!(refusal(with_row(literal(v, vec![1.0; G_HEAD_DIM + 1]))).contains("width"));

    let empty = CacheRowIntervention::zero(v, LAYER, 0, []).unwrap_err();
    assert!(empty.to_string().contains("names no position"));
    let lie = VectorProvenance::Literal {
        sha256: "00".into(),
    };
    let bad = CacheRowIntervention::replace(v, LAYER, 0, [SOURCE], vec![1.0; G_HEAD_DIM], lie);
    assert!(bad
        .unwrap_err()
        .to_string()
        .contains("not the bytes declared"));
    let nan = vec![f32::NAN; G_HEAD_DIM];
    let provenance = VectorProvenance::Literal {
        sha256: vector_sha256(&nan),
    };
    let bad = CacheRowIntervention::replace(v, LAYER, 0, [SOURCE], nan, provenance);
    assert!(bad.unwrap_err().to_string().contains("non-finite"));
    let provenance = VectorProvenance::Literal {
        sha256: vector_sha256(&[]),
    };
    let bad = CacheRowIntervention::replace(v, LAYER, 0, [SOURCE], vec![], provenance);
    assert!(bad.unwrap_err().to_string().contains("empty"));

    // K3: a captured key only where it was captured; a captured row of its own kind.
    let (vector, provenance) = captured(CacheRow::Key, SOURCE + 1);
    let moved =
        CacheRowIntervention::replace(CacheRow::Key, LAYER, 0, [SOURCE], vector, provenance);
    assert!(moved.unwrap_err().to_string().contains("only at position"));
    let (vector, provenance) = captured(CacheRow::Value, SOURCE);
    let crossed =
        CacheRowIntervention::replace(CacheRow::Key, LAYER, 0, [SOURCE], vector, provenance);
    assert!(crossed.unwrap_err().to_string().contains("of its own kind"));
    let (vector, provenance) = captured(CacheRow::Value, SOURCE + 1);
    assert!(
        CacheRowIntervention::replace(v, LAYER, 0, [SOURCE], vector, provenance).is_ok(),
        "a captured value may move position"
    );

    // K6: one row per address; the two rows at one address coexist.
    let first = CacheRowIntervention::zero(v, LAYER, 0, [SOURCE, 3]).unwrap();
    let second = CacheRowIntervention::zero(v, LAYER, 0, [3]).unwrap();
    let overlap = with_row(first.clone()).with_cache_row(second).unwrap_err();
    assert!(overlap.to_string().contains("share layer"));
    let key = CacheRowIntervention::zero(CacheRow::Key, LAYER, 0, [3]).unwrap();
    assert!(with_row(first).with_cache_row(key).is_ok());
}

/// V7/K6: the hash, the counts, the unreached addresses and the kernel need.
#[test]
fn identity_and_receipt_terms() {
    let ctx = HeadIntervention::zero(HeadAddress::new(0, 0, [2]).unwrap());
    let ctx_only = HeadInterventionPlan::none().with(ctx).unwrap();
    assert!(ctx_only.needs_kernel());
    assert!(ctx_only.cache_rows().is_none());
    let row = CacheRowIntervention::zero(CacheRow::Key, LAYER, 0, [SOURCE, 99]).unwrap();
    assert_eq!((row.layer(), row.kv_head()), (LAYER, 0));
    assert_eq!(row.positions().collect::<Vec<_>>(), vec![SOURCE, 99]);
    let both = ctx_only.clone().with_cache_row(row.clone()).unwrap();
    assert_ne!(ctx_only.declaration_sha256(), both.declaration_sha256());
    let as_value = CacheRowIntervention::zero(CacheRow::Value, LAYER, 0, [SOURCE, 99]).unwrap();
    assert_ne!(
        with_row(row.clone()).declaration_sha256(),
        with_row(as_value).declaration_sha256(),
        "the row joins the hash"
    );
    let rows_only = with_row(row);
    assert!(!rows_only.is_none() && !rows_only.needs_kernel());
    assert_eq!(rows_only.cache_rows().declared(), 1);
    assert_eq!(rows_only.cache_rows().rows().len(), 1);
    assert_eq!(
        rows_only.cache_rows().unreached(5),
        vec![(CacheRow::Key, LAYER, 0, 99)]
    );
    assert_eq!(CacheRowKind::Zero.name(), "zero");
    assert_eq!(CacheRowKind::Replace.name(), "replace");
    assert_eq!(CacheRow::Key.name(), "key");
    assert_eq!(CacheRow::Value.name(), "value");

    let capture = CacheRowCapture::at([(CacheRow::Key, LAYER, 0, SOURCE)]);
    let missing = capture.intervention(
        "donor",
        (CacheRow::Key, LAYER, 0, SOURCE),
        LAYER,
        0,
        [SOURCE],
    );
    assert!(missing
        .unwrap_err()
        .to_string()
        .contains("no key row was captured"));
}
