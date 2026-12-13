//! V3-INTERVENE-3/4, VP5/KP5: a cache-row firing is on the record at its source
//! position; the receipt counts declared and applied value rows apart from
//! the `ctx_h` family, names an address the run never reached, and the
//! record replays equal.

use super::*;
use crate::vindex3::record::{CacheRowName, Kind};
use larql_vindex::format::vindex3::opplan::exec::intervene::InterventionPlan;
use larql_vindex::format::vindex3::opplan::exec::intervene_heads::HeadInterventionPlan;
use larql_vindex::format::vindex3::opplan::exec::intervene_rows::{CacheRow, CacheRowIntervention};

const LAYER: usize = 1;
const SOURCE: usize = 1;
/// A source address past the golden run's last position.
const NEVER: usize = 99;

fn recorded(declared: &HeadInterventionPlan, complete: bool) -> RunRecord {
    let f = fixture();
    let backend = ReferenceBackend::new();
    let ops = PreparedOperands::load(&f.plan, &f.store, &backend, ExecutionSlice::Full).unwrap();
    let mut recorder =
        RunRecorder::for_image(identity(), &ops, None).with_head_interventions(declared);
    let mut kv = RowKvState::default();
    let mut session = DecodeSession::over_prepared(&f.plan, &ops, &backend, &mut kv).unwrap();
    for &t in G_TOKENS.iter() {
        session
            .step_intervened(t, &mut recorder, &InterventionPlan::none(), declared)
            .unwrap();
    }
    if complete {
        recorder.complete();
    }
    recorder.finish()
}

#[test]
fn a_value_row_firing_is_on_the_record_and_counted_on_the_receipt() {
    let declared = HeadInterventionPlan::none()
        .with_cache_row(
            CacheRowIntervention::zero(CacheRow::Key, LAYER, 0, [SOURCE, NEVER]).unwrap(),
        )
        .unwrap();
    let record = recorded(&declared, true);

    assert!(record.identity.head_intervention_sha256.is_some());
    assert_eq!(
        record.receipt.head_interventions_declared, 0,
        "no ctx_h entry"
    );
    assert_eq!(record.receipt.head_interventions_applied, 0);
    assert_eq!(record.receipt.cache_row_interventions_declared, 1);
    assert_eq!(record.receipt.cache_row_interventions_applied, 1);
    let refusal = record
        .receipt
        .cache_row_intervention_refusal
        .as_deref()
        .unwrap();
    assert!(refusal.contains(&format!(
        "key row at layer {LAYER} kv head 0 position {NEVER}"
    )));

    let fired: Vec<_> = record
        .events
        .iter()
        .filter_map(|e| match &e.event {
            EventKind::CacheRowIntervened {
                row,
                layer,
                kv_head,
                intervention,
            } => Some((e.position, *row, *layer, *kv_head, *intervention)),
            _ => None,
        })
        .collect();
    assert_eq!(
        fired,
        vec![(SOURCE, CacheRowName::Key, LAYER, 0, Kind::Zero)]
    );

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("run.jsonl");
    record.write_jsonl(&path).unwrap();
    assert_eq!(
        RunRecord::read_jsonl(&path).unwrap(),
        record,
        "replay equal"
    );
}

#[test]
fn an_incomplete_run_names_no_value_refusal_and_an_empty_plan_counts_nothing() {
    let declared = HeadInterventionPlan::none()
        .with_cache_row(CacheRowIntervention::zero(CacheRow::Value, LAYER, 0, [NEVER]).unwrap())
        .unwrap();
    let incomplete = recorded(&declared, false);
    assert_eq!(incomplete.receipt.cache_row_interventions_declared, 1);
    assert_eq!(incomplete.receipt.cache_row_intervention_refusal, None);

    let baseline = recorded(&HeadInterventionPlan::none(), true);
    assert_eq!(baseline.receipt.cache_row_interventions_declared, 0);
    assert_eq!(baseline.receipt.cache_row_interventions_applied, 0);
    assert_eq!(baseline.receipt.cache_row_intervention_refusal, None);
}
