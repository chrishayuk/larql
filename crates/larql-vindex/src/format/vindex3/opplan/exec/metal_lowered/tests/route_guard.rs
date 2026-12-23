//! A step whose router named an expert past the end of the table completes
//! like any other: expert 0 ran in its place, and a counter is the only
//! trace. The session must read the counter and refuse the output.
//!
//! The counter is bumped here from the host, as the gather kernel does on
//! the device, so the tests need no broken router.

use super::super::LoweredSession;
use super::admission::{refusal, step_bits, with_session, CAPACITY, TOKENS};

const BAD_IDS: u32 = 2;
const REFUSED: &str = "expert 0 ran in their place";

/// Count `BAD_IDS` clamped ids, as the kernel would.
fn clamp_routes(session: &LoweredSession<'_>) {
    let guard = &session.gpu.route_guard;
    let counted = guard.total() + BAD_IDS;
    // SAFETY: a 4-byte shared buffer the guard owns, and no kernel in this
    // file's dense fixture writes it.
    unsafe { std::ptr::write_volatile(guard.counter.contents() as *mut u32, counted) };
}

#[test]
fn a_step_that_ran_a_substituted_expert_is_refused_until_it_is_dropped() {
    with_session(|session| {
        let control: Vec<_> = TOKENS.iter().map(|&t| step_bits(session, t)).collect();
        session.reset();
        assert_eq!(step_bits(session, TOKENS[0]), control[0]);

        clamp_routes(session);
        let why = refusal(session.step(TOKENS[1]));
        assert!(why.contains(REFUSED) && why.contains("named 2"), "{why}");
        assert_eq!(session.position(), 1, "the refused position is not taken");
        assert!(session.last_logits().is_none(), "its logits are not read");

        // Still refused, although the counter has not moved again.
        let submitted = session.submissions();
        assert!(refusal(session.step(TOKENS[1])).contains(REFUSED));
        assert!(refusal(session.verify(&TOKENS[1..2])).contains(REFUSED));
        assert_eq!(session.submissions(), submitted, "nothing reached the GPU");

        session.truncate(1).unwrap();
        assert_eq!(step_bits(session, TOKENS[1]), control[1]);

        clamp_routes(session);
        assert!(refusal(session.step(TOKENS[2])).contains(REFUSED));
        session.reset();
        let replay: Vec<_> = TOKENS.iter().map(|&t| step_bits(session, t)).collect();
        assert_eq!(replay, control);
    });
}

#[test]
fn a_verify_block_that_ran_a_substituted_expert_is_refused() {
    with_session(|session| {
        let healthy = session.verify(&TOKENS).unwrap();
        session.reset();
        clamp_routes(session);
        assert!(refusal(session.verify(&TOKENS)).contains(REFUSED));
        assert_eq!(session.position(), 0);
        session.reset();
        assert_eq!(session.verify(&TOKENS).unwrap(), healthy);
    });
}

/// `quiesce` cannot return an error, so a refused look-ahead must yield no
/// id and no position, and the next call must say why.
#[test]
fn a_look_ahead_that_ran_a_substituted_expert_yields_nothing() {
    with_session(|session| {
        session.step(TOKENS[0]).unwrap().unwrap();
        session.begin_decode();
        let next = session.step(TOKENS[1]).unwrap().unwrap();
        clamp_routes(session);
        assert_eq!(session.quiesce(), None);
        assert_eq!(session.position(), 2);
        assert!(session.last_logits().is_none());
        assert!(refusal(session.step(next)).contains(REFUSED));
        session.truncate(2).unwrap();
        session.step(next).unwrap().unwrap();
    });
}

/// A look-ahead nobody continues from is dropped with its count: the step
/// that replaces it did not run a substituted expert.
#[test]
fn a_discarded_look_ahead_does_not_refuse_the_step_that_replaces_it() {
    with_session(|session| {
        session.step(TOKENS[0]).unwrap().unwrap();
        session.begin_decode();
        let next = session.step(TOKENS[1]).unwrap().unwrap();
        clamp_routes(session);
        let other = TOKENS.into_iter().find(|&t| t != next).unwrap();
        session.step(other).expect("the discarded step's count");
        assert_eq!(session.position(), CAPACITY - 1);
    });
}
