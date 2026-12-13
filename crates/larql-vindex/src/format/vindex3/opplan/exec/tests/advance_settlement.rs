//! A single step or a prefill that fails is settled the way a block is: the
//! continuation is put back, or it is declared unusable. And what cannot run
//! at all is refused before the continuation moves.

use super::golden::{G_VOCAB, G_WINDOW};
use super::step_many_logits::{bits, failed_token, token, FailingHead, NoRollback, HEAD_FAILURE};
use crate::format::vindex3::opplan::exec::decode::DecodeSession;
use crate::format::vindex3::opplan::exec::kv::{KvState, RowKvState};
use crate::format::vindex3::opplan::exec::prefill_prepared;
use crate::format::vindex3::opplan::exec::prepared::{ExecutionSlice, PreparedOperands};
use crate::format::vindex3::opplan::exec::reference::ReferenceBackend;

const OUTSIDE: &str = "outside the embedding table";
const UNUSABLE: &str = "unusable and must be discarded";

/// Prefill positions `from..to` of the shared token stream, as logit bits.
fn prompt(from: usize, to: usize) -> Vec<u32> {
    (from..to).map(token).collect()
}

#[test]
fn a_failed_prefill_is_put_back_and_can_be_retried() {
    let (_container, plan, store) = super::decode::fixture();
    let backend = FailingHead::new();
    let ops = PreparedOperands::load(&plan, &store, &backend, ExecutionSlice::Full).unwrap();
    for held in [0, 1, G_WINDOW + 1] {
        let next = prompt(held, held + G_WINDOW + 1);
        let wrong: Vec<u32> = (held..held + 3).map(failed_token).collect();
        let run = |fail: bool| {
            let mut kv = RowKvState::default();
            if held > 0 {
                prefill_prepared(&plan, &ops, &prompt(0, held), &backend, &mut kv).unwrap();
            }
            if fail {
                backend.arm(true);
                let error = prefill_prepared(&plan, &ops, &wrong, &backend, &mut kv)
                    .unwrap_err()
                    .to_string();
                backend.arm(false);
                assert!(error.contains(HEAD_FAILURE), "{error}");
                assert_eq!(
                    (kv.position(), kv.rows(0).end()),
                    (held, held),
                    "rows left behind"
                );
            }
            let out = prefill_prepared(&plan, &ops, &next, &backend, &mut kv).unwrap();
            let mut session = DecodeSession::over_prepared(&plan, &ops, &backend, &mut kv).unwrap();
            let after = session.step(token(held + next.len())).unwrap();
            (bits(&out.logits.unwrap()), bits(&after.logits.unwrap()))
        };
        assert_eq!(run(true), run(false), "{held} positions held");
    }
}

#[test]
fn a_failed_step_is_put_back_and_can_be_retried() {
    let (_container, plan, store) = super::decode::fixture();
    let backend = FailingHead::new();
    for held in [0, 1, G_WINDOW + 1] {
        let run = |fail: bool| {
            let mut kv = RowKvState::default();
            let mut session =
                DecodeSession::with_kv_state(&plan, &store, &backend, &mut kv).unwrap();
            for t in prompt(0, held) {
                session.step(t).unwrap();
            }
            if fail {
                backend.arm(true);
                let error = session
                    .step(failed_token(held))
                    .map(|_| ())
                    .unwrap_err()
                    .to_string();
                backend.arm(false);
                assert!(error.contains(HEAD_FAILURE), "{error}");
                assert!(!error.contains(UNUSABLE), "{error}");
                assert_eq!(session.position(), held);
            }
            let after: Vec<_> = prompt(held, held + G_WINDOW)
                .into_iter()
                .map(|t| bits(&session.step(t).unwrap().logits.unwrap()))
                .collect();
            after
        };
        assert_eq!(run(true), run(false), "{held} positions held");
    }
}

/// With no rollback the state matches no position, so nothing may use it again.
#[test]
fn a_failure_that_cannot_be_put_back_makes_the_state_unusable() {
    let (_container, plan, store) = super::decode::fixture();
    let backend = FailingHead::new();
    let ops = PreparedOperands::load(&plan, &store, &backend, ExecutionSlice::Full).unwrap();

    let mut stepped = NoRollback::default();
    let mut session = DecodeSession::over_prepared(&plan, &ops, &backend, &mut stepped).unwrap();
    backend.arm(true);
    let failed = session.step(token(0)).map(|_| ()).unwrap_err().to_string();
    backend.arm(false);
    assert!(
        failed.contains(HEAD_FAILURE) && failed.contains(UNUSABLE),
        "{failed}"
    );
    let refused = session.step(token(0)).map(|_| ()).unwrap_err().to_string();
    assert!(refused.contains(UNUSABLE), "{refused}");
    drop(session);

    let mut prefilled = NoRollback::default();
    backend.arm(true);
    let failed = prefill_prepared(&plan, &ops, &prompt(0, 2), &backend, &mut prefilled)
        .unwrap_err()
        .to_string();
    backend.arm(false);
    assert!(
        failed.contains(HEAD_FAILURE) && failed.contains(UNUSABLE),
        "{failed}"
    );

    for mut kv in [stepped, prefilled] {
        let refused = prefill_prepared(&plan, &ops, &prompt(0, 2), &backend, &mut kv)
            .map(|_| ())
            .unwrap_err()
            .to_string();
        assert!(refused.contains(UNUSABLE), "{refused}");
    }
}

/// A refusal that came before anything ran is not a failure to settle: even
/// a provider with no rollback keeps its state.
#[test]
fn a_token_outside_the_vocabulary_is_refused_and_moves_nothing() {
    let (_container, plan, store) = super::decode::fixture();
    let backend = ReferenceBackend::new();
    let ops = PreparedOperands::load(&plan, &store, &backend, ExecutionSlice::Full).unwrap();
    for bad in [G_VOCAB as u32, u32::MAX] {
        let mut kv = NoRollback::default();
        prefill_prepared(&plan, &ops, &prompt(0, 2), &backend, &mut kv).unwrap();
        let refused = prefill_prepared(&plan, &ops, &[token(2), bad], &backend, &mut kv)
            .map(|_| ())
            .unwrap_err()
            .to_string();
        assert!(refused.contains(OUTSIDE), "{refused}");
        {
            let mut session = DecodeSession::over_prepared(&plan, &ops, &backend, &mut kv).unwrap();
            for refused in [
                session.step(bad).map(|_| ()),
                session.step_many(&[token(2), bad]).map(|_| ()),
            ] {
                let refused = refused.unwrap_err().to_string();
                assert!(refused.contains(OUTSIDE), "{refused}");
            }
        }
        assert_eq!((kv.position(), kv.rows(0).end()), (2, 2));
        assert!(kv.invalidated().is_none());
        prefill_prepared(&plan, &ops, &prompt(2, 4), &backend, &mut kv).unwrap();
    }
}
