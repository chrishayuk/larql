//! Random sequences of edits, rollbacks, resets and inference, held against a clean session.
//!
//! After every inference in a sequence, a new session is given only the edits that should still be in effect
//! and must compute the same thing: the log probabilities as bits, and the printed ranking. A session that
//! kept anything of an undone edit, or lost part of a live one, disagrees. Whatever a session holds on to
//! between statements has to pass this.
//!
//! Sequences move between two models with the same shapes and different weights. Some steps are statements that
//! must be refused or fail, such as an edit to an element another edit holds, or one made for the other model:
//! they must change nothing.
//!
//! A failure prints its seed and the statements that led to it.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use larql_lql::Session;

use crate::live_support::*;
use crate::support::*;

const SEEDS: std::ops::Range<u64> = 0..8;
const STEPS: usize = 18;
/// Patches for [`EDITABLE`]. The first two may be in effect together. The third is another form of edit to the
/// same tensor, and the fourth shares columns with the first: a session refuses both combinations.
const PATCHES: [(Kind, std::ops::Range<usize>, &str); 4] = [
    (Kind::UpdateWeights, 0..16, "update"),
    (Kind::UpdateWeights, 100..116, "update-b"),
    (Kind::AddLowRank, 40..56, "low-rank"),
    (Kind::UpdateWeights, 8..24, "update-over"),
];
/// The model the patches were made for, as an index into the bound containers.
const EDITABLE: usize = 0;
/// The same model with [`OTHER_COLUMNS`] edited and compiled in. No edit of this test applies to it.
const OTHER: usize = 1;
const OTHER_COLUMNS: std::ops::Range<usize> = 150..166;
/// What a session says when an edit would give one tensor two forms.
const MIXED: &str = "one tensor takes one form";
/// … when another edit holds an element.
const OVERLAPPING: &str = "edits to one element are not composed";
/// … when a patch was made for another model.
const ELSEWHERE: &str = "this edit was written against another artifact";
/// … when the model was itself compiled from an edit.
const PATCHED_SOURCE: &str = "patching a patched container is not supported";
/// The columns a directly staged edit uses, as an `UPDATE WEIGHTS`.
const STAGED: std::ops::Range<usize> = 200..216;

const FAILING: usize = 3;

/// Statements that fail, each at a different point: while binding, while reading a patch, and in the forward
/// pass, where the third token is outside the model's vocabulary.
fn failing(fx: &Fixture) -> [String; FAILING] {
    let missing = fx.container.join("no-such-file");
    [
        format!("USE \"{}\";", q(&missing)),
        format!("APPLY PATCH \"{}\";", q(&missing)),
        "INFER TOKENS (3, 17, 4294967295, 42) SCORE TARGETS (5);".to_string(),
    ]
}

/// What should be in effect: the bound model, indices into [`PATCHES`] in application order, and whether an edit
/// is staged.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
struct Effect {
    model: usize,
    applied: Vec<usize>,
    staged: bool,
}

fn overlap(a: &std::ops::Range<usize>, b: &std::ops::Range<usize>) -> bool {
    a.start < b.end && b.start < a.end
}

impl Effect {
    /// Why an edit has to be refused now, if it has to be: one patch, or with `None` the staged edit.
    fn refuses(&self, patch: Option<usize>) -> Option<&'static str> {
        if self.model == OTHER {
            return Some(patch.map_or(PATCHED_SOURCE, |_| ELSEWHERE));
        }
        let (kind, columns) = patch.map_or((Kind::UpdateWeights, STAGED), |p| {
            (PATCHES[p].0, PATCHES[p].1.clone())
        });
        let live = self
            .applied
            .iter()
            .map(|p| (PATCHES[*p].0, PATCHES[*p].1.clone()))
            .chain(self.staged.then_some((Kind::UpdateWeights, STAGED)));
        for (other, held) in live {
            if (other == Kind::UpdateWeights) != (kind == Kind::UpdateWeights) {
                return Some(MIXED);
            }
            if overlap(&held, &columns) {
                return Some(OVERLAPPING);
            }
        }
        None
    }
}

/// Run an edit that the session must refuse for `refusal`, or accept; whether it took effect.
fn edit(s: &mut Session, effect: &Effect, refusal: Option<&str>, stmt: &str) -> bool {
    match (try_run(s, stmt), refusal) {
        (Ok(_), None) => true,
        (Err(said), Some(reason)) if said.contains(reason) => false,
        (outcome, _) => panic!("{stmt} with {effect:?} in effect: {outcome:?}"),
    }
}

#[derive(Debug, Clone, Copy)]
enum Step {
    Apply(usize),
    Remove(usize),
    Stage,
    Discard,
    /// Bind this model, the same one included.
    Rebind(usize),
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
            // Most rebinds return to the model that takes edits.
            0 => Step::Rebind(if self.below(3) == 0 { OTHER } else { EDITABLE }),
            8 => Step::Fail(self.below(FAILING)),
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
fn from_scratch(
    fx: &Fixture,
    models: &[PathBuf; 2],
    vlps: &[PathBuf],
    effect: &Effect,
) -> Computed {
    let mut s = session_on(&models[effect.model]);
    for &patch in &effect.applied {
        apply(&mut s, &vlps[patch]);
    }
    if effect.staged {
        run(&mut s, &statement(fx, Kind::UpdateWeights, STAGED, ""));
    }
    computed(&mut s)
}

/// [`EDITABLE`] and [`OTHER`].
fn models(fx: &Fixture) -> [PathBuf; 2] {
    let other = fx.path("other.vindex3");
    let mut s = session_on(&fx.container);
    run(
        &mut s,
        &statement(fx, Kind::UpdateWeights, OTHER_COLUMNS, ""),
    );
    run(
        &mut s,
        &format!("COMPILE CURRENT INTO VINDEX \"{}\";", q(&other)),
    );
    [fx.container.clone(), other]
}

#[test]
fn random_sequences_compute_what_a_clean_session_computes() {
    sequences(None);
}

/// The same sequences in a session that keeps its weights. The clean sessions never do.
#[test]
fn random_sequences_compute_the_same_with_weights_kept_in_memory() {
    sequences(Some(u64::MAX));
}

fn sequences(resident: Option<u64>) {
    let fx = inferable();
    let vlps: Vec<_> = PATCHES
        .iter()
        .map(|(kind, columns, name)| save_vlp(&fx, *kind, columns.clone(), name))
        .collect();
    let models = models(&fx);
    let mut clean: HashMap<Effect, Computed> = HashMap::new();
    let failing = failing(&fx);
    let mut failed = [0; FAILING];
    let mut refused = HashSet::new();
    for seed in SEEDS {
        let mut draw = Draw(seed);
        let mut effect = Effect::default();
        let mut taken = Vec::new();
        let mut s = Session::new();
        s.set_resident_memory(resident);
        run(&mut s, &format!("USE \"{}\";", q(&models[EDITABLE])));
        let mut reused = 0;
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
                    let refusal = effect.refuses(Some(patch));
                    if edit(&mut s, &effect, refusal, &stmt) {
                        effect.applied.push(patch);
                    }
                    refused.extend(refusal);
                }
                Step::Remove(patch) => {
                    remove(&mut s, &vlps[patch]);
                    effect.applied.retain(|p| *p != patch);
                }
                Step::Stage => {
                    let stmt = statement(&fx, Kind::UpdateWeights, STAGED, "");
                    let refusal = effect.refuses(None);
                    effect.staged = edit(&mut s, &effect, refusal, &stmt);
                    refused.extend(refusal);
                }
                Step::Discard => {
                    run(&mut s, "DISCARD WEIGHT EDITS;");
                    effect.staged = false;
                }
                Step::Rebind(model) => {
                    run(&mut s, &format!("USE \"{}\";", q(&models[model])));
                    effect = Effect {
                        model,
                        ..Effect::default()
                    };
                }
                Step::Fail(statement) => {
                    let stmt = &failing[statement];
                    assert!(try_run(&mut s, stmt).is_err(), "{stmt} succeeded");
                    failed[statement] += 1;
                }
                Step::Infer => {
                    let got = computed(&mut s);
                    // Two executions of one state: the second has nothing left to prepare.
                    if let Some(report) = s.residency() {
                        assert!(report.held.is_some() && report.reused > 0, "{report:?}");
                        reused += 1;
                    }
                    let want = clean
                        .entry(effect.clone())
                        .or_insert_with(|| from_scratch(&fx, &models, &vlps, &effect));
                    assert_eq!(&got, want, "seed {seed}, after {taken:?}");
                }
            }
        }
        assert_eq!(reused > 0, resident.is_some(), "seed {seed}");
    }
    // The sequences have to reach states worth comparing, and those states have to differ.
    assert!(clean.len() >= 8, "only {} states reached", clean.len());
    for reason in [MIXED, OVERLAPPING, ELSEWHERE, PATCHED_SOURCE] {
        assert!(
            refused.contains(reason),
            "no edit was refused for: {reason}"
        );
    }
    assert!(clean.keys().any(|e| e.model == OTHER));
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
