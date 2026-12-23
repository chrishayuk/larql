//! GRAPH-EDGE-1 on the golden plan: a head executed as a fixed edge is
//! the head whose `ctx_h` was replaced by the weighted value rows at the
//! edge's sources — computed without its query rows (and, when its KV
//! head is wholly edged, its key rows) or its scores — and reports what
//! it skipped. Refusals and the boundary rule are tested here too.

use super::decode::fixture;
use super::golden::{G_HEAD_DIM, G_LAYERS, G_Q_HEADS, G_TOKENS};
use crate::format::vindex3::opplan::exec::decode::DecodeSession;
use crate::format::vindex3::opplan::exec::fixed_edge::{EdgeFiring, EdgeSource, FixedEdge};
use crate::format::vindex3::opplan::exec::intervene::{
    vector_sha256, InterventionPlan, VectorProvenance,
};
use crate::format::vindex3::opplan::exec::intervene_heads::{
    HeadAddress, HeadIntervention, HeadInterventionPlan,
};
use crate::format::vindex3::opplan::exec::kv::RowKvState;
use crate::format::vindex3::opplan::exec::observe::{
    AttentionHeadRecord, NoopObserver, StepEvent, StepObserver,
};
use crate::format::vindex3::opplan::exec::operands::OperandStore;
use crate::format::vindex3::opplan::exec::production::ProductionBackend;
use crate::format::vindex3::opplan::exec::reference::ReferenceBackend;
use crate::format::vindex3::opplan::ComponentOpPlan;
use std::collections::BTreeMap;

pub(super) const L: usize = 0;
/// Edged logits differ from the replaced run only by the order a row
/// subset is projected in.
const TOLERANCE: f32 = 1e-5;

/// Every head's value rows at layer `L`, by (head, position), from a
/// plain run: the rows an edge at `L` reads, which nothing at `L` changes.
#[derive(Default)]
struct ValueTap {
    wants: bool,
    rows: BTreeMap<(usize, usize), Vec<f32>>,
}

impl StepObserver for ValueTap {
    fn event(&mut self, _event: StepEvent) {}
    fn wants_attention_heads(&self) -> bool {
        self.wants
    }
    fn attention_head(&mut self, layer: usize, record: AttentionHeadRecord<'_>) {
        if layer != L {
            return;
        }
        for (i, row) in record.source_values.iter().enumerate() {
            self.rows
                .insert((record.head, record.source_start + i), row.to_vec());
        }
    }
}

pub(super) fn value_rows(
    plan: &ComponentOpPlan,
    store: &OperandStore,
) -> BTreeMap<(usize, usize), Vec<f32>> {
    let backend = ProductionBackend::new();
    let mut session =
        DecodeSession::new(plan, store, &backend, Box::new(RowKvState::default())).unwrap();
    let mut tap = ValueTap {
        wants: true,
        ..ValueTap::default()
    };
    for &t in &G_TOKENS {
        session.step_observed(t, &mut tap).unwrap();
    }
    tap.rows
}

pub(super) fn run(
    plan: &ComponentOpPlan,
    store: &OperandStore,
    heads: &HeadInterventionPlan,
) -> Result<(Vec<Vec<f32>>, Vec<EdgeFiring>), crate::error::VindexError> {
    let backend = ProductionBackend::new();
    let mut session = DecodeSession::new(plan, store, &backend, Box::new(RowKvState::default()))?;
    let mut logits = Vec::new();
    let mut firings = Vec::new();
    for &t in &G_TOKENS {
        let out =
            session.step_intervened(t, &mut NoopObserver, &InterventionPlan::none(), heads)?;
        logits.push(out.logits.unwrap());
        firings.extend(out.edge_firings);
    }
    Ok((logits, firings))
}

/// The `ctx_h` replacement an edge must equal: at each position, the
/// weighted value rows at the edge's resolved sources.
pub(super) fn replaced_plan(
    edges: &[FixedEdge],
    rows: &BTreeMap<(usize, usize), Vec<f32>>,
) -> HeadInterventionPlan {
    let mut plan = HeadInterventionPlan::none();
    for edge in edges {
        for p in 0..G_TOKENS.len() {
            let mut ctx = vec![0.0f32; G_HEAD_DIM];
            for (source, weight) in edge.resolve(p, 0) {
                for (c, v) in ctx.iter_mut().zip(&rows[&(edge.head, source)]) {
                    *c += weight * v;
                }
            }
            let address = HeadAddress::new(edge.layer, edge.head, [p]).unwrap();
            let provenance = VectorProvenance::Literal {
                sha256: vector_sha256(&ctx),
            };
            plan = plan
                .with(HeadIntervention::replace(address, ctx, provenance).unwrap())
                .unwrap();
        }
    }
    plan
}

pub(super) fn assert_close(a: &[Vec<f32>], b: &[Vec<f32>]) {
    for (p, (x, y)) in a.iter().zip(b).enumerate() {
        let worst = x
            .iter()
            .zip(y)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(worst <= TOLERANCE, "position {p}: max |Δlogit| {worst}");
    }
}

pub(super) fn edged(edges: &[FixedEdge]) -> HeadInterventionPlan {
    edges
        .iter()
        .cloned()
        .fold(HeadInterventionPlan::none(), |plan, e| {
            plan.with_edge(e).unwrap()
        })
}

#[test]
fn a_previous_token_edge_is_its_value_rows_replaced_and_skips_its_query_rows() {
    let (_c, plan, store) = fixture();
    let rows = value_rows(&plan, &store);
    let edges = [FixedEdge::previous(L, 1)];
    let (edge_logits, firings) = run(&plan, &store, &edged(&edges)).unwrap();
    let (replaced_logits, _) = run(&plan, &store, &replaced_plan(&edges, &rows)).unwrap();
    assert_close(&edge_logits, &replaced_logits);

    assert_eq!(firings.len(), G_TOKENS.len(), "one firing per position");
    for (p, f) in firings.iter().enumerate() {
        assert_eq!((f.layer, f.head, f.position), (L, 1, p));
        assert_eq!(f.q_rows_skipped, G_HEAD_DIM);
        assert_eq!(f.k_rows_skipped, 0, "its KV head is shared with live heads");
        assert_eq!(f.sources_read, 1);
        assert!(f.keys_not_scored >= 1 && f.keys_not_scored <= p + 1);
    }
}

#[test]
fn edging_every_head_of_a_kv_group_skips_its_key_rows_too() {
    let (_c, plan, store) = fixture();
    let rows = value_rows(&plan, &store);
    let edges: Vec<FixedEdge> = (0..G_Q_HEADS)
        .map(|h| {
            FixedEdge::new(
                L,
                h,
                vec![(EdgeSource::Offset(0), 0.25), (EdgeSource::Offset(1), 0.75)],
            )
            .unwrap()
        })
        .collect();
    let (edge_logits, firings) = run(&plan, &store, &edged(&edges)).unwrap();
    let (replaced_logits, _) = run(&plan, &store, &replaced_plan(&edges, &rows)).unwrap();
    assert_close(&edge_logits, &replaced_logits);
    assert_eq!(firings.len(), G_Q_HEADS * G_TOKENS.len());
    assert!(firings.iter().all(|f| f.k_rows_skipped == G_HEAD_DIM));
    assert!(firings
        .iter()
        .all(|f| f.sources_read == if f.position == 0 { 1 } else { 2 }));
}

#[test]
fn an_edge_moves_the_run_and_a_wrong_edge_moves_it_differently() {
    let (_c, plan, store) = fixture();
    let (base, _) = run(&plan, &store, &HeadInterventionPlan::none()).unwrap();
    let (prev, _) = run(&plan, &store, &edged(&[FixedEdge::previous(L, 0)])).unwrap();
    let back2 = FixedEdge::new(L, 0, vec![(EdgeSource::Offset(2), 1.0)]).unwrap();
    let (two, _) = run(&plan, &store, &edged(&[back2])).unwrap();
    assert_ne!(base.last(), prev.last());
    assert_ne!(prev.last(), two.last());
    // Position 0: the previous edge falls back to the position itself.
    assert_eq!(prev[0].len(), base[0].len());
}

#[test]
fn the_boundary_rule_drops_unreachable_sources_and_renormalises() {
    let mix = FixedEdge::new(
        L,
        0,
        vec![(EdgeSource::Offset(1), 0.5), (EdgeSource::Position(0), 0.5)],
    )
    .unwrap();
    assert_eq!(mix.resolve(0, 0), vec![(0, 1.0)]);
    assert_eq!(mix.resolve(3, 0), vec![(2, 0.5), (0, 0.5)]);
    // A sliding start past position 0 drops the first-token source.
    assert_eq!(mix.resolve(4, 2), vec![(3, 1.0)]);
    let far = FixedEdge::new(L, 0, vec![(EdgeSource::Offset(5), 1.0)]).unwrap();
    assert_eq!(far.resolve(2, 0), vec![(2, 1.0)], "nothing reachable: self");
    assert_eq!(far.sources(), &[(EdgeSource::Offset(5), 1.0)]);
}

#[test]
fn malformed_edges_are_refused_at_construction() {
    let refuse = |sources: Vec<(EdgeSource, f32)>, needle: &str| {
        let text = FixedEdge::new(L, 0, sources).unwrap_err().to_string();
        assert!(text.contains(needle), "`{text}` lacks `{needle}`");
    };
    refuse(vec![], "names no source");
    refuse(
        vec![(EdgeSource::Offset(1), f32::NAN)],
        "finite and positive",
    );
    refuse(vec![(EdgeSource::Offset(1), 0.0)], "finite and positive");
    refuse(
        vec![(EdgeSource::Offset(1), 0.5), (EdgeSource::Offset(1), 0.5)],
        "twice",
    );
    refuse(vec![(EdgeSource::Offset(1), 0.5)], "sum to");
    let twice = HeadInterventionPlan::none()
        .with_edge(FixedEdge::previous(L, 0))
        .unwrap()
        .with_edge(FixedEdge::previous(L, 0));
    assert!(twice.unwrap_err().to_string().contains("two edges"));
}

#[test]
fn an_edge_the_plan_or_backend_cannot_serve_is_refused_before_a_token() {
    let (_c, plan, store) = fixture();
    let refuse = |heads: HeadInterventionPlan, needle: &str| {
        let text = run(&plan, &store, &heads).unwrap_err().to_string();
        assert!(text.contains(needle), "`{text}` lacks `{needle}`");
    };
    refuse(
        edged(&[FixedEdge::previous(G_LAYERS, 0)]),
        "does not execute",
    );
    refuse(edged(&[FixedEdge::previous(L, G_Q_HEADS)]), "query heads");

    let reference = ReferenceBackend::new();
    let mut session =
        DecodeSession::new(&plan, &store, &reference, Box::new(RowKvState::default())).unwrap();
    let text = session
        .step_intervened(
            G_TOKENS[0],
            &mut NoopObserver,
            &InterventionPlan::none(),
            &edged(&[FixedEdge::previous(L, 0)]),
        )
        .unwrap_err()
        .to_string();
    assert!(text.contains("not served"), "{text}");
}

#[test]
fn per_head_observation_at_an_edged_layer_is_refused() {
    let (_c, plan, store) = fixture();
    let backend = ProductionBackend::new();
    let mut session =
        DecodeSession::new(&plan, &store, &backend, Box::new(RowKvState::default())).unwrap();
    let mut tap = ValueTap {
        wants: true,
        ..ValueTap::default()
    };
    let text = session
        .step_intervened(
            G_TOKENS[0],
            &mut tap,
            &InterventionPlan::none(),
            &edged(&[FixedEdge::previous(L, 0)]),
        )
        .unwrap_err()
        .to_string();
    assert!(text.contains("no attention distribution"), "{text}");
}

#[test]
fn an_edge_changes_the_declaration_hash_and_no_edge_leaves_it() {
    let none = HeadInterventionPlan::none();
    let one = edged(&[FixedEdge::previous(L, 0)]);
    let other = edged(&[FixedEdge::previous(L, 1)]);
    assert!(!one.is_none());
    assert!(none.edges().is_none());
    assert_eq!(one.edges().edges().len(), 1);
    assert_ne!(none.declaration_sha256(), one.declaration_sha256());
    assert_ne!(one.declaration_sha256(), other.declaration_sha256());
}

/// The miniature with per-query-head sink logits: an edge has no sink mass
/// to keep, so admission refuses it.
#[test]
fn an_edge_on_a_layer_with_attention_sinks_is_refused() {
    use crate::format::vindex3::inspect::inspect_container;
    use crate::format::vindex3::opplan::plan_component_ops;
    let (_dir, container) = super::sinks_bias::full_fixture(None);
    let inspection = inspect_container(container.path(), false).unwrap();
    let outcome = plan_component_ops(&inspection, container.path(), "target").unwrap();
    assert!(outcome.closed(), "{:?}", outcome.defects);
    let plan = outcome.plan.unwrap();
    let store = OperandStore::open(container.path(), &inspection).unwrap();
    let text = run(&plan, &store, &edged(&[FixedEdge::previous(L, 0)]))
        .unwrap_err()
        .to_string();
    assert!(text.contains("attention sinks"), "{text}");
}

/// A Q/K norm over the full projection takes its statistic from every
/// head's rows, so an edge that skips one head's rows would rescale the
/// rest. The same norm per head is served.
#[test]
fn an_edge_under_a_norm_spanning_all_heads_is_refused() {
    use crate::format::vindex3::opplan::exec::prepared::{ExecutionSlice, PreparedOperands};
    use crate::format::vindex3::opplan::QkNormOp;
    use larql_models::config::QkNormScope;
    let (_c, mut plan, store) = fixture();
    let ops = PreparedOperands::load(
        &plan,
        &store,
        &ProductionBackend::new(),
        ExecutionSlice::Full,
    )
    .unwrap();
    let edges = edged(&[FixedEdge::previous(L, 0)]);
    for (scope, served) in [
        (QkNormScope::PerHead, true),
        (QkNormScope::FullProjection, false),
    ] {
        let op = plan.layers[L].attention.softmax_mut().unwrap();
        op.qk_norm = Some(QkNormOp {
            scope,
            weight_offset: 0.0,
            q: op.q.clone(),
            k: op.k.clone(),
        });
        let admitted = edges.edges().admit(&plan, &ops);
        assert_eq!(admitted.is_ok(), served, "{scope:?}: {admitted:?}");
        if let Err(e) = admitted {
            assert!(e.to_string().contains("spans all heads"), "{e}");
        }
    }
}

#[test]
fn absolute_and_offset_sources_hash_apart() {
    let offset = edged(&[FixedEdge::new(L, 0, vec![(EdgeSource::Offset(0), 1.0)]).unwrap()]);
    let position = edged(&[FixedEdge::new(L, 0, vec![(EdgeSource::Position(0), 1.0)]).unwrap()]);
    assert_ne!(offset.declaration_sha256(), position.declaration_sha256());
}
