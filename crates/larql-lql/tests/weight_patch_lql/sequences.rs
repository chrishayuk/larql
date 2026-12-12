//! Random sequences of edits, rollbacks, resets and inference, held against a clean session.
//!
//! After every inference in a sequence, a new session is given only the edits that should still be in effect
//! and must compute the same thing: the log probabilities as bits, and the printed ranking. A session that
//! kept anything of an undone edit, or lost part of a live one, disagrees. Whatever a session holds on to
//! between statements has to pass this.
//!
//! Some steps are statements that must fail: they must change nothing.
//!
//! A failure prints its seed and the statements that led to it.

use std::collections::HashMap;

use larql_lql::Session;

use crate::live_support::*;
use crate::support::*;

const SEEDS: std::ops::Range<u64> = 0..6;
const STEPS: usize = 16;
/// Patches over disjoint columns. The first two may be in effect together; the third is another form of edit
/// to the same tensor, which a session refuses to mix with them.
const PATCHES: [(Kind, std::ops::Range<usize>, &str); 3] = [
    (Kind::UpdateWeights, 0..16, "update"),
    (Kind::UpdateWeights, 100..116, "update-b"),
    (Kind::AddLowRank, 40..56, "low-rank"),
];
/// What a session says when an edit would give one tensor two forms.
const MIXED: &str = "one tensor takes one form";
/// The columns a directly staged edit uses, as an `UPDATE WEIGHTS`.
const STAGED: std::ops::Range<usize> = 200..216;

/// Statements that fail, each at a different point: while binding, while reading a patch, and in the forward
/// pass, where the third token is outside the model's vocabulary.
fn failing(fx: &Fixture) -> [String; 3] {
    let missing = fx.container.join("no-such-file");
    [
        format!("USE \"{}\";", q(&missing)),
        format!("APPLY PATCH \"{}\";", q(&missing)),
        "INFER TOKENS (3, 17, 4294967295, 42) SCORE TARGETS (5);".to_string(),
    ]
}

/// What should be in effect: indices into [`PATCHES`] in application order, and whether an edit is staged.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
struct Effect {
    applied: Vec<usize>,
    staged: bool,
}

impl Effect {
    /// Whether adding an edit of `kind` would mix two forms.
    fn refuses(&self, kind: Kind) -> bool {
        let delta = kind == Kind::UpdateWeights;
        (self.staged && !delta)
            || self
                .applied
                .iter()
                .any(|p| (PATCHES[*p].0 == Kind::UpdateWeights) != delta)
    }
}

/// Run an edit that the session must refuse exactly when it would mix forms; whether it took effect.
fn edit(s: &mut Session, effect: &Effect, kind: Kind, stmt: &str) -> bool {
    match (try_run(s, stmt), effect.refuses(kind)) {
        (Ok(_), false) => true,
        (Err(refusal), true) if refusal.contains(MIXED) => false,
        (outcome, _) => panic!("{stmt} with {effect:?} in effect: {outcome:?}"),
    }
}

#[derive(Debug, Clone, Copy)]
enum Step {
    Apply(usize),
    Remove(usize),
    Stage,
    Discard,
    Rebind,
    Fail(usize),
    Infer,
}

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

    /// A step that is legal now. A third of all steps infer.
    fn step(&mut self, now: &Effect) -> Step {
        if self.below(3) == 0 {
            return Step::Infer;
        }
        let patch = self.below(PATCHES.len());
        match self.below(9) {
            0 => Step::Rebind,
            8 => Step::Fail(patch),
            1 | 2 if !now.staged => Step::Stage,
            1 | 2 => Step::Discard,
            _ if now.applied.contains(&patch) => Step::Remove(patch),
            _ => Step::Apply(patch),
        }
    }
}

/// What a session computes: each next token's log probability, as bits, and the ranking it prints.
#[derive(Debug, PartialEq)]
struct Computed {
    logprobs: Vec<u64>,
    ranking: Vec<String>,
}

/// Both execution paths: a reporting session steps token by token, a printing one prefills.
fn computed(s: &mut Session) -> Computed {
    s.set_reporting(true);
    run(
        s,
        "INFER TOKENS (3, 17, 5, 42) SCORE TARGETS (17, 5, 42, 9);",
    );
    let report = s.take_report().expect("a scored INFER reports");
    s.set_reporting(false);
    let logprobs = report["runs"][0]["score"]["logprobs"]
        .as_array()
        .unwrap_or_else(|| panic!("no log probabilities in {report}"))
        .iter()
        .map(|v| v.as_f64().unwrap().to_bits())
        .collect();
    Computed {
        logprobs,
        ranking: infer(s),
    }
}

/// The same edits in a session that has never seen any other.
fn from_scratch(fx: &Fixture, vlps: &[std::path::PathBuf], effect: &Effect) -> Computed {
    let mut s = session_on(&fx.container);
    for &patch in &effect.applied {
        apply(&mut s, &vlps[patch]);
    }
    if effect.staged {
        run(&mut s, &statement(fx, Kind::UpdateWeights, STAGED, ""));
    }
    computed(&mut s)
}

#[test]
fn random_sequences_compute_what_a_clean_session_computes() {
    let fx = inferable();
    let vlps: Vec<_> = PATCHES
        .iter()
        .map(|(kind, columns, name)| save_vlp(&fx, *kind, columns.clone(), name))
        .collect();
    let mut clean: HashMap<Effect, Computed> = HashMap::new();
    let failing = failing(&fx);
    let mut failed = [0; 3];
    let mut refused = 0;
    for seed in SEEDS {
        let mut draw = Draw(seed);
        let mut effect = Effect::default();
        let mut taken = Vec::new();
        let mut s = session_on(&fx.container);
        for at in 0..STEPS {
            let step = if at + 1 == STEPS {
                Step::Infer
            } else {
                draw.step(&effect)
            };
            taken.push(step);
            match step {
                Step::Apply(patch) => {
                    let stmt = format!("APPLY PATCH \"{}\";", q(&vlps[patch]));
                    if edit(&mut s, &effect, PATCHES[patch].0, &stmt) {
                        effect.applied.push(patch);
                    } else {
                        refused += 1;
                    }
                }
                Step::Remove(patch) => {
                    remove(&mut s, &vlps[patch]);
                    effect.applied.retain(|p| *p != patch);
                }
                Step::Stage => {
                    let kind = Kind::UpdateWeights;
                    if edit(&mut s, &effect, kind, &statement(&fx, kind, STAGED, "")) {
                        effect.staged = true;
                    } else {
                        refused += 1;
                    }
                }
                Step::Discard => {
                    run(&mut s, "DISCARD WEIGHT EDITS;");
                    effect.staged = false;
                }
                Step::Rebind => {
                    run(&mut s, &format!("USE \"{}\";", q(&fx.container)));
                    effect = Effect::default();
                }
                Step::Fail(statement) => {
                    let stmt = &failing[statement];
                    assert!(try_run(&mut s, stmt).is_err(), "{stmt} succeeded");
                    failed[statement] += 1;
                }
                Step::Infer => {
                    let got = computed(&mut s);
                    let want = clean
                        .entry(effect.clone())
                        .or_insert_with(|| from_scratch(&fx, &vlps, &effect));
                    assert_eq!(&got, want, "seed {seed}, after {taken:?}");
                }
            }
        }
    }
    // The sequences have to reach states worth comparing, and those states have to differ.
    assert!(clean.len() >= 8, "only {} states reached", clean.len());
    assert!(refused > 0, "no sequence met a refusal");
    assert!(failed.iter().all(|n| *n > 0), "{failed:?}");
    assert!(clean.keys().any(|e| e.applied.len() > 1));
    assert!(clean.keys().any(|e| e.staged && !e.applied.is_empty()));
    let base = &clean[&Effect::default()];
    for (effect, computed) in &clean {
        assert_eq!(
            computed.logprobs == base.logprobs,
            *effect == Effect::default(),
            "{effect:?} computes the base model"
        );
    }
}
