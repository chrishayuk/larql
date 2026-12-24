//! The position table's last row is the session's last position, refused by
//! name before any GPU work in every arm.

use super::super::admission::refusal;
use super::{bits, miniature, step_each, CAPACITY};
use crate::format::vindex3::fixtures_gpt2::{
    miniature_gpt2, GPT2_POSITIONS, GPT2_TOKENS, GPT2_VOCAB,
};

const PAST: &str = "is past the learned position table's 16 rows";

/// One more position than the table has rows for, and fewer than the KV
/// cache holds: only the table can refuse the last.
fn too_many() -> Vec<u32> {
    const { assert!(GPT2_POSITIONS + 1 < CAPACITY) };
    (0..=GPT2_POSITIONS)
        .map(|i| (i * GPT2_TOKENS.len() + 1) as u32 % GPT2_VOCAB as u32)
        .collect()
}

#[test]
fn the_table_runs_to_its_last_row() {
    let run = miniature(miniature_gpt2);
    let tokens = &too_many()[..GPT2_POSITIONS];
    run.assert_reads_every_fact(tokens, &[]);
}

#[test]
fn a_position_past_the_table_is_refused_before_any_gpu_work() {
    let run = miniature(miniature_gpt2);
    let tokens = too_many();
    let (last, fits) = tokens.split_last().unwrap();
    run.lowered(&run.plan, |session| {
        assert_eq!(session.max_positions(), GPT2_POSITIONS);

        let why = refusal(session.prefill(&tokens));
        assert!(why.contains(PAST), "{why}");
        let why = refusal(session.verify(&tokens));
        assert!(why.contains(PAST), "{why}");
        assert_eq!((session.position(), session.submissions()), (0, 0));

        let control = step_each(session, fits);
        let submitted = session.submissions();
        for _ in 0..2 {
            let why = refusal(session.step(*last));
            assert!(why.contains("position 16") && why.contains(PAST), "{why}");
        }
        assert!(refusal(session.prefill(&[*last])).contains(PAST));
        assert!(refusal(session.verify(&[*last])).contains(PAST));
        assert_eq!(session.position(), GPT2_POSITIONS);
        assert_eq!(session.submissions(), submitted, "nothing reached the GPU");

        // The refusals moved nothing: the last row replays to the same bits.
        session.truncate(GPT2_POSITIONS - 1).unwrap();
        let replay = step_each(session, &fits[GPT2_POSITIONS - 1..]);
        assert_eq!(bits(&replay[0]), bits(control.last().unwrap()));
    });
}

/// The chain's look-ahead gathers on the device, ahead of the host: it must
/// stop at the table too, not only the step that would consume it.
#[test]
fn a_greedy_chain_runs_no_look_ahead_past_the_table() {
    let run = miniature(miniature_gpt2);
    run.lowered(&run.plan, |session| {
        let mut next = session.step(GPT2_TOKENS[0]).unwrap().unwrap();
        session.begin_decode();
        for _ in 1..GPT2_POSITIONS {
            next = session.step(next).unwrap().unwrap();
        }
        assert_eq!(session.submissions(), GPT2_POSITIONS as u64);
        assert!(refusal(session.step(next)).contains(PAST));
        assert_eq!(session.submissions(), GPT2_POSITIONS as u64);
    });
}
