//! A step or block the session cannot run is refused before anything moves.
//!
//! "Nothing moved" is checked by what is read afterwards: the steps that
//! follow a refusal must give the bits of a session that never saw one.

use larql_compute_metal::MetalBackend;

use super::super::LoweredSession;
use crate::format::vindex3::encode::encode_system;
use crate::format::vindex3::fixtures::dense_f32_model;
use crate::format::vindex3::inspect::inspect_container;
use crate::format::vindex3::opplan::exec::backend::{WeightFormat, WeightFormats};
use crate::format::vindex3::opplan::exec::operands::OperandStore;
use crate::format::vindex3::opplan::plan_component_ops;

pub(super) const CAPACITY: usize = 4;
pub(super) const TOKENS: [u32; CAPACITY] = [1, 3, 2, 4];
const NO_SUCH_TOKEN: u32 = u32::MAX;

/// Hand `body` a fresh session of [`CAPACITY`] positions over the dense fixture.
pub(super) fn with_session(body: impl FnOnce(&mut LoweredSession<'_>)) {
    let source = tempfile::tempdir().unwrap();
    dense_f32_model(source.path());
    let inventory = larql_models::inventory::build_inventory(source.path()).unwrap();
    let container = tempfile::tempdir().unwrap();
    encode_system(&[("target".to_string(), inventory)], container.path()).unwrap();
    let inspection = inspect_container(container.path(), false).unwrap();
    let outcome = plan_component_ops(&inspection, container.path(), "target").unwrap();
    let plan = outcome.plan.unwrap();
    let store = OperandStore::open(container.path(), &inspection).unwrap();
    let gpu = MetalBackend::new().expect("a Metal device and its shaders");
    let formats = WeightFormats::uniform(WeightFormat::F16);
    let mut keep = Vec::new();
    let mut session =
        LoweredSession::new(&gpu, &plan, &store, formats, CAPACITY, &mut keep).unwrap();
    body(&mut session);
}

pub(super) fn step_bits(session: &mut LoweredSession<'_>, token: u32) -> Vec<u32> {
    session.step(token).unwrap();
    let logits = session.last_logits().expect("the fixture has a head");
    logits.iter().map(|v| v.to_bits()).collect()
}

pub(super) fn refusal<T: std::fmt::Debug>(result: Result<T, crate::error::VindexError>) -> String {
    result.expect_err("must be refused").to_string()
}

#[test]
fn a_step_at_capacity_is_refused_and_the_session_stays_usable() {
    with_session(|session| {
        let control: Vec<_> = TOKENS.iter().map(|&t| step_bits(session, t)).collect();
        let submitted = session.submissions();

        for _ in 0..2 {
            let why = refusal(session.step(TOKENS[0]));
            assert!(why.contains("exceeds the session's 4 positions"), "{why}");
        }
        let why = refusal(session.step_capturing(TOKENS[0]));
        assert!(why.contains("exceeds the session's 4 positions"), "{why}");

        assert_eq!(session.position(), CAPACITY);
        assert_eq!(session.submissions(), submitted, "nothing reached the GPU");

        session.truncate(CAPACITY - 1).unwrap();
        assert_eq!(step_bits(session, TOKENS[3]), control[3]);
        session.reset();
        let replay: Vec<_> = TOKENS.iter().map(|&t| step_bits(session, t)).collect();
        assert_eq!(replay, control);
    });
}

#[test]
fn a_greedy_chain_stops_at_capacity() {
    with_session(|session| {
        let mut next = session.step(TOKENS[0]).unwrap().unwrap();
        session.begin_decode();
        for _ in 1..CAPACITY {
            next = session.step(next).unwrap().unwrap();
        }
        let why = refusal(session.step(next));
        assert!(why.contains("exceeds the session's 4 positions"), "{why}");
        assert_eq!(session.position(), CAPACITY);
    });
}

#[test]
fn a_token_outside_the_vocabulary_is_refused_before_it_moves_anything() {
    with_session(|session| {
        let control: Vec<_> = TOKENS.iter().map(|&t| step_bits(session, t)).collect();
        session.reset();
        let mut seen = vec![step_bits(session, TOKENS[0])];
        let why = refusal(session.step(NO_SUCH_TOKEN));
        assert!(why.contains("outside the embedding table"), "{why}");
        let why = refusal(session.verify(&[TOKENS[1], NO_SUCH_TOKEN]));
        assert!(why.contains("outside the embedding table"), "{why}");
        assert_eq!(session.position(), 1);
        seen.extend(TOKENS[1..].iter().map(|&t| step_bits(session, t)));
        assert_eq!(seen, control);
    });
}

/// Not only the token that breaks the rule: the ones before it must not run.
#[test]
fn a_prompt_that_cannot_finish_is_refused_before_its_first_token() {
    with_session(|session| {
        let first = step_bits(session, TOKENS[0]);
        let submitted = session.submissions();
        let why = refusal(session.prefill(&TOKENS));
        assert!(why.contains("exceeds the session's 4 positions"), "{why}");
        let why = refusal(session.prefill(&[TOKENS[1], NO_SUCH_TOKEN]));
        assert!(why.contains("outside the embedding table"), "{why}");
        assert_eq!(session.position(), 1);
        assert_eq!(session.submissions(), submitted, "nothing reached the GPU");

        session.prefill(&TOKENS[1..]).unwrap().unwrap();
        let after = session.last_logits().expect("the fixture has a head");
        session.reset();
        assert_eq!(step_bits(session, TOKENS[0]), first);
        let mut control = Vec::new();
        for &t in &TOKENS[1..] {
            control = step_bits(session, t);
        }
        assert_eq!(
            after.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            control
        );
    });
}
