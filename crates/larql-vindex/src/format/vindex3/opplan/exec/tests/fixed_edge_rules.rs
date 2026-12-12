//! GRAPH-EQUIV-001 on the golden plan: a conditional edge. A rule that
//! sends a head to other sources is the `ctx_h` replacement those sources
//! give; a rule that runs it dense is the dense head, bit for bit where
//! every position falls back; an edge that can fall back keeps its key
//! rows; a rule over a position entered without a token is refused.

use super::decode::fixture;
use super::fixed_edge::{assert_close, edged, run, value_rows, L};
use super::golden::{G_HEAD_DIM, G_Q_HEADS, G_TOKENS};
use crate::format::vindex3::opplan::exec::decode::DecodeSession;
use crate::format::vindex3::opplan::exec::fixed_edge::{
    EdgeAction, EdgeRule, EdgeSource, FixedEdge,
};
use crate::format::vindex3::opplan::exec::intervene::{
    vector_sha256, InterventionPlan, VectorProvenance,
};
use crate::format::vindex3::opplan::exec::intervene_heads::{
    HeadAddress, HeadIntervention, HeadInterventionPlan,
};
use crate::format::vindex3::opplan::exec::kv::RowKvState;
use crate::format::vindex3::opplan::exec::observe::NoopObserver;
use crate::format::vindex3::opplan::exec::production::ProductionBackend;

/// A rule matching the token at `p - offset` when it is `G_TOKENS[i]`.
fn when(offset: usize, i: usize, then: EdgeAction) -> EdgeRule {
    EdgeRule::new(offset, [G_TOKENS[i]], then).unwrap()
}

fn token_at(q: usize) -> Result<u32, crate::error::VindexError> {
    Ok(G_TOKENS[q])
}

#[test]
fn a_source_rule_is_the_replacement_its_sources_give() {
    let (_c, plan, store) = fixture();
    let rows = value_rows(&plan, &store);
    // Previous token by default; two back when the previous token is the
    // fixture's second token (so position 2 only).
    let edge = FixedEdge::previous(L, 1).with_rule(when(
        1,
        1,
        EdgeAction::Sources(vec![(EdgeSource::Offset(2), 1.0)]),
    ));
    let (edge_logits, firings) = run(&plan, &store, &edged(std::slice::from_ref(&edge))).unwrap();

    let mut replaced = HeadInterventionPlan::none();
    for p in 0..G_TOKENS.len() {
        let sources = edge.resolve_at(p, 0, &token_at).unwrap().unwrap();
        let mut ctx = vec![0.0f32; G_HEAD_DIM];
        for (source, weight) in sources {
            for (c, v) in ctx.iter_mut().zip(&rows[&(1, source)]) {
                *c += weight * v;
            }
        }
        let provenance = VectorProvenance::Literal {
            sha256: vector_sha256(&ctx),
        };
        let address = HeadAddress::new(L, 1, [p]).unwrap();
        replaced = replaced
            .with(HeadIntervention::replace(address, ctx, provenance).unwrap())
            .unwrap();
    }
    let (replaced_logits, _) = run(&plan, &store, &replaced).unwrap();
    assert_close(&edge_logits, &replaced_logits);
    assert_eq!(
        edge.resolve_at(2, 0, &token_at).unwrap(),
        Some(vec![(0, 1.0)])
    );
    assert!(firings.iter().all(|f| !f.dense_fallback));
    assert!(firings.iter().all(|f| f.k_rows_skipped == 0));
}

#[test]
fn a_dense_rule_at_every_position_is_the_plain_run_bit_for_bit() {
    let (_c, plan, store) = fixture();
    let (base, _) = run(&plan, &store, &HeadInterventionPlan::none()).unwrap();
    let edges: Vec<FixedEdge> = (0..G_Q_HEADS)
        .map(|h| {
            FixedEdge::previous(L, h)
                .with_rule(EdgeRule::new(0, G_TOKENS, EdgeAction::Dense).unwrap())
        })
        .collect();
    let (logits, firings) = run(&plan, &store, &edged(&edges)).unwrap();
    for (a, b) in base.iter().zip(&logits) {
        assert!(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()));
    }
    assert_eq!(firings.len(), G_Q_HEADS * G_TOKENS.len());
    assert!(firings
        .iter()
        .all(|f| f.dense_fallback && f.q_rows_skipped == 0 && f.keys_not_scored == 0));
}

#[test]
fn an_edge_that_can_fall_back_keeps_its_key_rows() {
    let (_c, plan, store) = fixture();
    // Every head of the KV group edged; one of them may run dense at the
    // fixture's last position, so no position may drop the group's keys.
    let mut edges: Vec<FixedEdge> = (0..G_Q_HEADS).map(|h| FixedEdge::previous(L, h)).collect();
    edges[0] = edges[0]
        .clone()
        .with_rule(when(0, G_TOKENS.len() - 1, EdgeAction::Dense));
    let (_, firings) = run(&plan, &store, &edged(&edges)).unwrap();
    let last = G_TOKENS.len() - 1;
    assert!(firings.iter().all(|f| f.k_rows_skipped == 0));
    assert!(firings
        .iter()
        .any(|f| f.head == 0 && f.position == last && f.dense_fallback));
    assert!(firings
        .iter()
        .filter(|f| f.position != last || f.head != 0)
        .all(|f| !f.dense_fallback && f.q_rows_skipped == G_HEAD_DIM));
}

#[test]
fn a_rule_refuses_an_empty_set_bad_sources_and_a_position_without_a_token() {
    let text = EdgeRule::new(1, [], EdgeAction::Dense)
        .unwrap_err()
        .to_string();
    assert!(text.contains("empty token set"), "{text}");
    let text = EdgeRule::new(
        1,
        [3],
        EdgeAction::Sources(vec![(EdgeSource::Offset(2), 0.5)]),
    )
    .unwrap_err()
    .to_string();
    assert!(text.contains("sum to"), "{text}");
    let rule = EdgeRule::new(1, [3, 4], EdgeAction::Dense).unwrap();
    assert_eq!((rule.offset(), rule.tokens().len()), (1, 2));
    assert_eq!(rule.then(), &EdgeAction::Dense);
    assert_eq!(FixedEdge::previous(L, 0).with_rule(rule).rules().len(), 1);

    // Position 0 entered as an external row; the rule at position 1 asks
    // about it.
    let (_c, plan, store) = fixture();
    let backend = ProductionBackend::new();
    let mut session =
        DecodeSession::new(&plan, &store, &backend, Box::new(RowKvState::default())).unwrap();
    let hidden = vec![0.1f32; super::golden::G_HIDDEN];
    session.step_embedding(&hidden).unwrap();
    let heads = edged(&[FixedEdge::previous(L, 0).with_rule(when(1, 0, EdgeAction::Dense))]);
    let text = session
        .step_intervened(
            G_TOKENS[1],
            &mut NoopObserver,
            &InterventionPlan::none(),
            &heads,
        )
        .unwrap_err()
        .to_string();
    assert!(text.contains("entered without one"), "{text}");
}

#[test]
fn rules_change_the_declaration_hash() {
    let plain = edged(&[FixedEdge::previous(L, 0)]);
    let dense = edged(&[FixedEdge::previous(L, 0).with_rule(when(1, 0, EdgeAction::Dense))]);
    let skip = edged(&[FixedEdge::previous(L, 0).with_rule(when(
        1,
        0,
        EdgeAction::Sources(vec![(EdgeSource::Offset(2), 1.0)]),
    ))]);
    assert_ne!(plain.declaration_sha256(), dense.declaration_sha256());
    assert_ne!(dense.declaration_sha256(), skip.declaration_sha256());
}
