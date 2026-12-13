//! An image that outlives the session using it: a session over a shared image
//! computes what one that prepared its own does, and an image answers only for
//! the store and the edits it was prepared with.

use std::sync::Arc;

use crate::format::vindex3::opplan::exec::decode::DecodeSession;
use crate::format::vindex3::opplan::exec::operands::{
    OperandEdit, OperandOverrides, OperandSource,
};
use crate::format::vindex3::opplan::exec::prepared::{ExecutionSlice, PreparedOperands};
use crate::format::vindex3::opplan::exec::production::ProductionBackend;
use crate::format::vindex3::opplan::exec::kv::RowKvState;
use crate::format::vindex3::opplan::{ComponentOpPlan, LayerFfn, OperandRef};

use super::draft_slice::hybrid;

const TOKENS: [u32; 4] = [1, 0, 2, 1];
const BF16_ONE: [u8; 2] = [0x80, 0x3f];

fn image(plan: &ComponentOpPlan, source: OperandSource<'_>) -> PreparedOperands {
    PreparedOperands::load(
        plan,
        source,
        &ProductionBackend::new(),
        ExecutionSlice::Full,
    )
    .unwrap()
}

fn dense_up(plan: &ComponentOpPlan) -> OperandRef {
    let up = plan.layers.iter().find_map(|layer| match &layer.ffn {
        Some(LayerFfn::Dense(op)) => Some(op.up.clone()),
        _ => None,
    });
    up.expect("the fixture has a dense layer")
}

fn bits(mut session: DecodeSession<'_, ProductionBackend>, tokens: &[u32]) -> Vec<u32> {
    let mut bits = Vec::new();
    for &token in tokens {
        let logits = session.step(token).unwrap().logits;
        bits.extend(
            logits
                .expect("the fixture has a head")
                .iter()
                .map(|v| v.to_bits()),
        );
    }
    bits
}

#[test]
fn sessions_over_one_shared_image_compute_what_their_own_would() {
    let (_h, plan, store) = hybrid();
    let backend = ProductionBackend::new();
    let state = || Box::new(RowKvState::default());
    let own = DecodeSession::new(&plan, &store, &backend, state()).unwrap();
    let want = bits(own, &TOKENS);

    let shared = Arc::new(image(&plan, (&store).into()));
    for _ in 0..2 {
        let session =
            DecodeSession::over_shared(&plan, Arc::clone(&shared), &backend, state()).unwrap();
        assert_eq!(bits(session, &TOKENS), want);
    }

    // Two sessions, one after the other, over state the caller keeps. The
    // second holds the only reference to the image.
    let mut kv = RowKvState::default();
    let (first, second) = TOKENS.split_at(2);
    let session =
        DecodeSession::over_shared_with_kv(&plan, Arc::clone(&shared), &backend, &mut kv).unwrap();
    let mut got = bits(session, first);
    let session = DecodeSession::over_shared_with_kv(&plan, shared, &backend, &mut kv).unwrap();
    got.extend(bits(session, second));
    assert_eq!(got, want);
}

#[test]
fn an_image_is_matched_to_its_store_whatever_edits_stand_on_it() {
    let (_h, _plan, store) = hybrid();
    let (_h2, _plan2, other) = hybrid();
    let overrides = OperandOverrides::new();
    let stamp = OperandSource::from(&store).stamp();
    let edited = OperandSource::overlaid(&store, &overrides).stamp();
    assert!(stamp.same_store(&edited));
    assert!(!stamp.same_store(&OperandSource::from(&other).stamp()));
}

/// Reading an operand once, when the image was prepared, counts for a later
/// set holding the same edits, and for no other.
#[test]
fn an_image_answers_only_for_the_edits_it_was_prepared_with() {
    let (_h, plan, store) = hybrid();
    let up = dense_up(&plan);
    let replaced = || {
        let bytes: Vec<u8> = BF16_ONE.repeat(up.shape.iter().product());
        let mut overrides = OperandOverrides::new();
        overrides.replace_bf16(&up, Arc::from(bytes)).unwrap();
        overrides
    };
    let first = replaced();
    let prepared = image(&plan, OperandSource::overlaid(&store, &first));
    assert!(first.unread_patched().is_empty(), "preparation reads it");

    let again = replaced();
    assert_eq!(again.unread_patched().len(), 1);
    again.credit_reads_of(&prepared).unwrap();
    assert!(again.unread_patched().is_empty());

    let mut different = replaced();
    let zeros = vec![0.0; up.shape[1]];
    different.push(
        &up,
        OperandEdit::Row {
            index: 0,
            values: zeros,
        },
    );
    let why = different.credit_reads_of(&prepared).unwrap_err();
    assert!(
        why.to_string().contains("not prepared with these edits"),
        "{why}"
    );
    assert_eq!(different.unread_patched().len(), 1, "nothing is credited");

    let none = OperandOverrides::new();
    assert!(none.credit_reads_of(&prepared).is_err());
    none.credit_reads_of(&image(&plan, (&store).into()))
        .unwrap();
}
