//! What an observer is told: on every record the write is still a sum, and
//! chaining what each write left reproduces the run.

use std::collections::BTreeMap;

use super::common::{encoded, Encoded};
use crate::format::vindex3::fixtures_gpt_neox::{miniature_gpt_neox, NEOX_TOKENS};
use crate::format::vindex3::fixtures_openai_gpt::{miniature_openai_gpt, GPT1_TOKENS};
use crate::format::vindex3::opplan::exec::observe::{
    leaving, CarrierWriteRecord, StepEvent, StepObserver, SublayerSite,
};
use crate::format::vindex3::opplan::exec::reference::ReferenceBackend;
use crate::format::vindex3::opplan::exec::{execute_plan_streaming, PlaneEvent};

pub(super) type Key = (usize, usize, SublayerSite);

#[derive(Debug, Clone, PartialEq)]
pub(super) struct Row {
    delta: Vec<f32>,
    after: Vec<f32>,
    normalised: Option<Vec<f32>>,
    leaving: Vec<f32>,
}

#[derive(Default)]
pub(super) struct Records {
    entering: Vec<Vec<f32>>,
    pub(super) rows: BTreeMap<Key, Row>,
}

impl StepObserver for Records {
    fn event(&mut self, _event: StepEvent) {}

    fn entering_carrier(&mut self, _position: usize, values: &[f32]) {
        self.entering.push(values.to_vec());
    }

    fn carrier_write(&mut self, r: CarrierWriteRecord<'_>) {
        let row = Row {
            delta: r.delta.to_vec(),
            after: r.after.to_vec(),
            normalised: r.normalised.map(<[f32]>::to_vec),
            leaving: r.leaving().into_owned(),
        };
        self.rows.insert((r.position, r.layer, r.site), row);
    }
}

pub(super) fn stepped<M>(run: &Encoded<M>, tokens: &[u32]) -> Records {
    let mut records = Records::default();
    let mut session = run.session(&ReferenceBackend);
    for &token in tokens {
        session.step_observed(token, &mut records).unwrap();
    }
    records
}

/// The whole-prompt traversal's records, in the same shape.
pub(super) fn traversed<M>(run: &Encoded<M>, tokens: &[u32]) -> BTreeMap<Key, Row> {
    let mut rows = BTreeMap::new();
    let mut sink = |event: PlaneEvent| {
        if let PlaneEvent::CarrierWrite(w) = event {
            for (i, delta) in w.deltas.iter().enumerate() {
                let normalised = w.normalised.map(|n| n[i].clone());
                let carrier = normalised.as_deref().unwrap_or(&w.after[i]);
                let input = w.layer_input.map(|d| d[i].as_slice());
                let row = Row {
                    delta: delta.clone(),
                    after: w.after[i].clone(),
                    leaving: leaving(carrier, input, w.layer_scale).into_owned(),
                    normalised,
                };
                rows.insert((w.base + i, w.layer, w.site), row);
            }
        }
        Ok(())
    };
    execute_plan_streaming(
        &run.plan,
        &run.store,
        tokens,
        &ReferenceBackend,
        None,
        &mut sink,
    )
    .unwrap();
    rows
}

/// Every record starts from what the one before it left, and adds its
/// delta to that: true on both forms, and false for GPT-1 if `after` were
/// chained instead.
pub(super) fn assert_chains(records: &Records, layers: usize) {
    for (position, entering) in records.entering.iter().enumerate() {
        let mut carrier = entering.clone();
        for layer in 0..layers {
            for site in [SublayerSite::Attention, SublayerSite::Ffn] {
                let row = &records.rows[&(position, layer, site)];
                let sum: Vec<f32> = carrier.iter().zip(&row.delta).map(|(c, d)| c + d).collect();
                assert_eq!(sum, row.after, "p{position} L{layer} {site:?}");
                carrier.clone_from(&row.leaving);
            }
        }
    }
}

#[test]
fn a_normed_carrier_reports_the_sum_and_what_replaced_it() {
    let run = encoded(miniature_openai_gpt);
    let records = stepped(&run, &GPT1_TOKENS);
    assert_chains(&records, run.plan.layers.len());
    assert!(records
        .rows
        .values()
        .all(|r| r.normalised.as_ref() == Some(&r.leaving) && r.leaving != r.after));
    assert_eq!(records.rows, traversed(&run, &GPT1_TOKENS));
}

#[test]
fn parallel_branches_still_write_one_after_the_other() {
    let run = encoded(miniature_gpt_neox);
    let records = stepped(&run, &NEOX_TOKENS);
    assert_chains(&records, run.plan.layers.len());
    assert!(records.rows.values().all(|r| r.normalised.is_none()));
    assert_eq!(records.rows, traversed(&run, &NEOX_TOKENS));
}
