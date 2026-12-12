//! Random sequences on one continuation, held against recomputation from the first token.
//!
//! A sequence mixes prefills, single steps and blocks with calls that fail: at the exit, after every layer
//! has changed the state, or on a token no model has. After each call that succeeds, a new continuation is
//! given the accepted tokens one step at a time, and both the logits and every row of the state must be the
//! same bits. State that a failure left behind, or that one kind of call leaves and another misreads, shows
//! up here whichever calls it takes to reach it.
//!
//! A failure prints its seed and the calls that led to it.

use super::golden::{G_VOCAB, G_WINDOW};
use super::step_many_logits::{bits, failed_token, token, FailingHead};
use crate::error::VindexError;
use crate::format::vindex3::opplan::exec::decode::DecodeSession;
use crate::format::vindex3::opplan::exec::kv::{KvState, RowKvState};
use crate::format::vindex3::opplan::exec::prefill_prepared;
use crate::format::vindex3::opplan::exec::prepared::{ExecutionSlice, PreparedOperands};
use crate::format::vindex3::opplan::ComponentOpPlan;

const SEEDS: std::ops::Range<u64> = 0..40;
const CALLS: usize = 12;
/// The longest prefill or block: past the sliding window in one call.
const WIDEST: usize = G_WINDOW + 2;

#[derive(Debug, Clone, Copy, PartialEq)]
enum Call {
    Prefill(usize),
    Step,
    StepMany(usize),
    StepManyLogits(usize),
}

const KINDS: usize = 4;

impl Call {
    fn kind(self) -> usize {
        match self {
            Call::Prefill(_) => 0,
            Call::Step => 1,
            Call::StepMany(_) => 2,
            Call::StepManyLogits(_) => 3,
        }
    }

    fn width(self) -> usize {
        match self {
            Call::Step => 1,
            Call::Prefill(width) | Call::StepMany(width) | Call::StepManyLogits(width) => width,
        }
    }
}

/// How a call goes.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Fate {
    Succeeds,
    /// The output head fails, after every layer has run.
    FailsAtTheExit,
    /// The last token is outside the vocabulary.
    BadToken,
}

const FATES: usize = 3;

/// A small fixed generator: the sequences must be the same on every platform and run.
struct Draw(u64);

impl Draw {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 33) as usize) % n
    }

    fn call(&mut self) -> (Call, Fate) {
        let width = 1 + self.below(WIDEST);
        let call = match self.below(KINDS) {
            0 => Call::Prefill(width),
            1 => Call::Step,
            2 => Call::StepMany(width),
            _ => Call::StepManyLogits(width),
        };
        let fate = match self.below(5) {
            0 => Fate::FailsAtTheExit,
            1 => Fate::BadToken,
            _ => Fate::Succeeds,
        };
        (call, fate)
    }
}

/// What a continuation holds for one layer: the positions, and their rows as bits.
#[derive(PartialEq)]
struct Held {
    positions: std::ops::Range<usize>,
    keys: Vec<Vec<u32>>,
    values: Vec<Vec<u32>>,
}

fn held(kv: &RowKvState, layers: usize) -> Vec<Held> {
    (0..layers)
        .map(|layer| {
            let view = kv.rows(layer);
            let (keys, values) = view.to_owned_rows();
            Held {
                positions: view.base()..view.end(),
                keys: keys.iter().map(|row| bits(row)).collect(),
                values: values.iter().map(|row| bits(row)).collect(),
            }
        })
        .collect()
}

/// One call on the continuation; the last position's logits when it succeeds.
fn run(
    plan: &ComponentOpPlan,
    ops: &PreparedOperands,
    backend: &FailingHead,
    kv: &mut RowKvState,
    call: Call,
    tokens: &[u32],
) -> Result<Vec<u32>, VindexError> {
    if let Call::Prefill(_) = call {
        let out = prefill_prepared(plan, ops, tokens, backend, kv)?;
        return Ok(bits(&out.logits.expect("logits")));
    }
    let mut session = DecodeSession::over_prepared(plan, ops, backend, kv)?;
    let logits = match call {
        Call::Step => session.step(tokens[0])?.logits.expect("logits"),
        Call::StepMany(_) => session.step_many(tokens)?.logits.expect("logits"),
        _ => session.step_many_logits(tokens)?.pop().expect("a row"),
    };
    Ok(bits(&logits))
}

#[test]
fn random_sequences_leave_what_recomputation_gives() {
    let (_container, plan, store) = super::decode::fixture();
    let backend = FailingHead::new();
    let ops = PreparedOperands::load(&plan, &store, &backend, ExecutionSlice::Full).unwrap();
    let layers = plan.layers.len();
    let mut seen = [[0usize; FATES]; KINDS];
    let mut succeeded_after_a_failure = 0;
    for seed in SEEDS {
        let mut draw = Draw(seed);
        let mut kv = RowKvState::default();
        let mut accepted: Vec<u32> = Vec::new();
        let mut calls = Vec::new();
        for _ in 0..CALLS {
            let (call, fate) = draw.call();
            calls.push((call, fate));
            seen[call.kind()][fate as usize] += 1;
            let at = accepted.len();
            let positions = at..at + call.width();
            let mut tokens: Vec<u32> = match fate {
                Fate::Succeeds => positions.map(token).collect(),
                // Not the tokens that follow, so a row left behind would show.
                _ => positions.map(failed_token).collect(),
            };
            if fate == Fate::BadToken {
                *tokens.last_mut().expect("at least one token") = G_VOCAB as u32;
            }
            backend.arm(fate == Fate::FailsAtTheExit);
            let got = run(&plan, &ops, &backend, &mut kv, call, &tokens);
            backend.arm(false);
            let context = || format!("seed {seed}, after {calls:?}");
            if fate != Fate::Succeeds {
                assert!(got.is_err(), "{}", context());
                assert_eq!(kv.position(), at, "{}", context());
                continue;
            }
            accepted.extend(&tokens);
            let mut fresh = RowKvState::default();
            let mut want = Vec::new();
            {
                let mut session =
                    DecodeSession::over_prepared(&plan, &ops, &backend, &mut fresh).unwrap();
                for t in &accepted {
                    want = bits(&session.step(*t).unwrap().logits.expect("logits"));
                }
            }
            let got = got.unwrap_or_else(|e| panic!("refused: {e}, {}", context()));
            assert_eq!(got, want, "logits: {}", context());
            assert_eq!(kv.position(), accepted.len(), "{}", context());
            assert!(
                held(&kv, layers) == held(&fresh, layers),
                "state: {}",
                context()
            );
            if calls.len() > 1 && calls[calls.len() - 2].1 != Fate::Succeeds {
                succeeded_after_a_failure += 1;
            }
        }
    }
    // Every kind of call has to have gone every way, and the sequences have to go on after failures.
    assert!(seen.iter().flatten().all(|n| *n > 0), "{seen:?}");
    assert!(succeeded_after_a_failure > 0);
}
