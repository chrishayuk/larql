//! I6 and I7 of IDENTITY-002: when a runtime may use an image again, and what
//! sessions running together may see of one another.
//!
//! The oracle throughout is a runtime that keeps nothing, opened separately
//! on the same container.

use larql_vindex::format::vindex3::opplan::exec::cpu::physical::{
    KQUANT_EXEC_ENV, KQUANT_EXEC_WIDEN,
};
use larql_vindex::format::vindex3::opplan::LayerFfn;

use super::super::{OperandEdit, OperandOverrides};
use super::*;

const UNLIMITED: u64 = u64::MAX;

type Runtime = Vindex3Runtime<ProductionBackend>;

fn runtime(container: &Path, resident: Option<u64>) -> Runtime {
    let mut runtime = Vindex3Runtime::open(container, COMPONENT, ProductionBackend::new()).unwrap();
    if let Some(bytes) = resident {
        runtime.stay_resident(bytes).unwrap();
    }
    runtime
}

/// An edit to one row of layer 0's down projection.
fn edit(runtime: &Runtime, value: f32) -> OperandOverrides {
    let mut overrides = OperandOverrides::new();
    push(runtime, &mut overrides, value, true);
    overrides
}

fn push(runtime: &Runtime, overrides: &mut OperandOverrides, value: f32, row: bool) {
    let Some(LayerFfn::Dense(ffn)) = &runtime.plan().layers[0].ffn else {
        panic!("layer 0 of the fixture is dense");
    };
    let index = 0;
    let edit = match row {
        true => OperandEdit::Row {
            index,
            values: vec![value; ffn.down.shape[1]],
        },
        false => OperandEdit::Column {
            index,
            values: vec![value; ffn.down.shape[0]],
        },
    };
    overrides.push(&ffn.down, edit);
}

/// The bits of every position's logits, through each way to execute: a
/// session that steps, a prefill that resumes, and a streamed traversal.
fn computed(runtime: &Runtime, overrides: Option<&OperandOverrides>) -> Vec<u32> {
    let none = OperandOverrides::new();
    let overrides = overrides.unwrap_or(&none);
    let mut logits = Vec::new();
    let mut session = runtime
        .session_overlaid(overrides, &row(runtime.plan()))
        .unwrap();
    for token in G_TOKENS {
        logits.extend(session.step(token).unwrap());
    }
    let mut kv = RowKvState::default();
    logits.extend(
        runtime
            .prefill_into_overlaid(&G_TOKENS, overrides, &mut kv)
            .unwrap(),
    );
    let mut resumed = runtime
        .session_with_kv_overlaid(&mut kv, overrides)
        .unwrap();
    logits.extend(resumed.step(G_TOKENS[0]).unwrap());
    let streamed = runtime
        .execute_streaming_overlaid(&G_TOKENS, overrides, &row(runtime.plan()), &mut |_| Ok(()))
        .unwrap();
    logits.extend(streamed.logits.expect("the fixture has a head"));
    logits.iter().map(|v| v.to_bits()).collect()
}

/// How many images `work` made `runtime` prepare.
fn prepared_by(runtime: &Runtime, work: impl FnOnce()) -> u64 {
    let before = runtime.residency().unwrap().prepared;
    work();
    runtime.residency().unwrap().prepared - before
}

#[test]
fn an_unchanged_model_is_prepared_once_and_computes_the_same() {
    let container = container_with(miniature_glimmer);
    let clean = runtime(container.path(), None);
    assert_eq!(clean.residency(), None, "residency is off unless asked for");
    let kept = runtime(container.path(), Some(UNLIMITED));
    let want = computed(&clean, None);
    assert_eq!(computed(&kept, None), want);
    assert_eq!(computed(&kept, None), want);
    let report = kept.residency().unwrap();
    assert_eq!(report.prepared, 1, "{report:?}");
    assert_eq!(report.reused, 7, "{report:?}");
    assert!(report.held.is_some() && report.held_bytes > 0, "{report:?}");
}

/// An edit made, reordered, made again and taken back: each state computes
/// what a clean runtime computes, and each change prepares an image.
#[test]
fn every_change_of_edits_prepares_again_and_undoing_one_restores_the_model() {
    let container = container_with(miniature_glimmer);
    let clean = runtime(container.path(), None);
    let kept = runtime(container.path(), Some(UNLIMITED));
    // A row and a column that cross: their order decides the shared element.
    let mut row_last = OperandOverrides::new();
    push(&kept, &mut row_last, 2.0, false);
    push(&kept, &mut row_last, -3.0, true);
    let mut column_last = OperandOverrides::new();
    push(&kept, &mut column_last, -3.0, true);
    push(&kept, &mut column_last, 2.0, false);
    let one = edit(&kept, -3.0);

    let mut seen = Vec::new();
    for overrides in [None, Some(&one), Some(&row_last), Some(&column_last), None] {
        let mut got = Vec::new();
        let prepared = prepared_by(&kept, || got = computed(&kept, overrides));
        assert_eq!(prepared, 1, "one image per state");
        assert_eq!(got, computed(&clean, overrides));
        seen.push(got);
    }
    assert_eq!(seen[0], seen[4], "the edits are gone");
    for (i, a) in seen[..4].iter().enumerate() {
        assert!(
            !seen[..i].contains(a),
            "state {i} computes another's result"
        );
    }

    // The same edits, made afresh, are the same model: nothing to prepare.
    computed(&kept, Some(&one));
    let again = edit(&kept, -3.0);
    assert_eq!(
        prepared_by(&kept, || drop(computed(&kept, Some(&again)))),
        0
    );
    // One set changed in place is not.
    let mut changing = edit(&kept, -3.0);
    push(&kept, &mut changing, 0.5, false);
    assert_eq!(
        prepared_by(&kept, || assert_eq!(
            computed(&kept, Some(&changing)),
            computed(&clean, Some(&changing))
        )),
        1
    );
}

/// The model a kept image is bound to is the one the runtime opened. Asking
/// to stay resident reads nothing from the container's path, so the path
/// cannot name another model by then.
///
/// Unix only: the test moves the container away while it is open, and Windows
/// refuses to rename a directory whose files are mapped ("Access is denied"),
/// so the property cannot be exercised there by a rename.
#[cfg(unix)]
#[test]
fn residency_is_bound_to_the_opened_model_and_not_to_a_path() {
    let container = container_with(miniature_glimmer);
    let clean = runtime(container.path(), None);
    let mut kept = runtime(container.path(), None);
    let away = container.path().with_extension("away");
    std::fs::rename(container.path(), &away).unwrap();
    let bound = kept.stay_resident(UNLIMITED);
    std::fs::rename(&away, container.path()).unwrap();
    bound.unwrap();
    assert_eq!(computed(&kept, None), computed(&clean, None));
    assert_eq!(kept.residency().unwrap().prepared, 1);
}

#[test]
fn a_failed_execution_leaves_the_next_one_correct() {
    let container = container_with(miniature_glimmer);
    let clean = runtime(container.path(), None);
    let kept = runtime(container.path(), Some(UNLIMITED));
    let edited = edit(&kept, -3.0);
    for overrides in [None, Some(&edited)] {
        let want = computed(&clean, overrides);
        assert_eq!(computed(&kept, overrides), want);
        let none = OperandOverrides::new();
        let mut session = kept
            .session_overlaid(overrides.unwrap_or(&none), &row(kept.plan()))
            .unwrap();
        session.step(G_TOKENS[0]).unwrap();
        assert!(session.step(u32::MAX).is_err(), "not in the vocabulary");
        assert_eq!(computed(&kept, overrides), want);
    }
}

#[test]
fn a_model_that_does_not_fit_is_refused_and_nothing_is_kept() {
    let container = container_with(miniature_glimmer);
    let refused = runtime(container.path(), Some(1));
    let why = refused
        .session(&row(refused.plan()))
        .err()
        .expect("refused");
    assert!(why.to_string().contains("does not fit"), "{why}");
    let report = refused.residency().unwrap();
    assert_eq!((report.prepared, report.held), (0, None));
}

/// Changing edits while a session still runs on the old image needs room for
/// both. Without it the change is refused, and the session is unaffected.
#[test]
fn an_image_still_in_use_counts_against_the_memory_allowed() {
    let container = container_with(miniature_glimmer);
    let clean = runtime(container.path(), None);
    let sized = runtime(container.path(), Some(UNLIMITED));
    computed(&sized, None);
    // Room for one image and half of another, over what one needs at its peak.
    let one = sized.residency().unwrap().held_bytes as u64;
    let kept = runtime(
        container.path(),
        Some(smallest_that_fits(container.path(), one) + one / 2),
    );
    let edited = edit(&kept, -3.0);

    let mut running = kept.session(&row(kept.plan())).unwrap();
    let mut reference = clean.session(&row(clean.plan())).unwrap();
    assert_eq!(running.step(1).unwrap(), reference.step(1).unwrap());
    let why = kept
        .session_overlaid(&edited, &row(kept.plan()))
        .err()
        .expect("two images do not fit");
    assert!(why.to_string().contains("sessions still open"), "{why}");
    assert_eq!(running.step(2).unwrap(), reference.step(2).unwrap());

    drop(running);
    assert_eq!(
        computed(&kept, Some(&edited)),
        computed(&clean, Some(&edited))
    );
}

/// The least memory this model is accepted in, by bisection from `at_least`.
fn smallest_that_fits(container: &Path, at_least: u64) -> u64 {
    let fits = |bytes: u64| {
        let runtime = runtime(container, Some(bytes));
        let opened = runtime.session(&row(runtime.plan())).is_ok();
        opened
    };
    let (mut low, mut high) = (0, at_least.max(1));
    while !fits(high) {
        low = high;
        high *= 2;
    }
    while high - low > 1 {
        let middle = low + (high - low) / 2;
        if fits(middle) {
            high = middle;
        } else {
            low = middle;
        }
    }
    high
}

/// Threads over one runtime, each with its own edits, interleaved. Every one
/// computes what it would alone.
#[test]
fn concurrent_sessions_see_only_their_own_edits() {
    const THREADS: usize = 4;
    const ROUNDS: usize = 6;
    let container = container_with(miniature_glimmer);
    let clean = runtime(container.path(), None);
    let kept = runtime(container.path(), Some(UNLIMITED));
    let edits: Vec<Option<OperandOverrides>> = (0..THREADS)
        .map(|i| (i > 0).then(|| edit(&clean, i as f32)))
        .collect();
    let want: Vec<Vec<u32>> = edits.iter().map(|e| computed(&clean, e.as_ref())).collect();
    for (i, a) in want.iter().enumerate() {
        assert!(!want[..i].contains(a), "thread {i} has a result of its own");
    }
    let start = std::sync::Barrier::new(THREADS);
    std::thread::scope(|scope| {
        for (mine, want) in edits.iter().zip(&want) {
            let (kept, start) = (&kept, &start);
            scope.spawn(move || {
                start.wait();
                for _ in 0..ROUNDS {
                    assert_eq!(&computed(kept, mine.as_ref()), want);
                }
            });
        }
    });
    let report = kept.residency().unwrap();
    let calls = (THREADS * ROUNDS * 4) as u64;
    assert_eq!(report.prepared + report.reused, calls, "{report:?}");
}

const CHILD_ENV: &str = "RESIDENT_SETTINGS_CHILD";
const CHILD_TEST: &str = "vindex3::tests::resident::settings_child";

/// Settings read when an image is prepared can change while a process runs.
/// In a child process, because the environment belongs to the whole process.
#[test]
fn a_changed_weight_policy_prepares_again() {
    let status = std::process::Command::new(std::env::current_exe().unwrap())
        .args([CHILD_TEST, "--exact", "--ignored", "--test-threads", "1"])
        .env(CHILD_ENV, "1")
        .output()
        .unwrap();
    let said = String::from_utf8_lossy(&status.stdout);
    assert!(status.status.success(), "{said}");
    assert!(said.contains("1 passed"), "the child ran no test: {said}");
}

#[test]
#[ignore = "run by a_changed_weight_policy_prepares_again"]
fn settings_child() {
    if std::env::var(CHILD_ENV).is_err() {
        return;
    }
    let container = container_with(miniature_glimmer);
    let kept = runtime(container.path(), Some(UNLIMITED));
    let mut digests = Vec::new();
    for value in [None, Some(KQUANT_EXEC_WIDEN)] {
        if let Some(value) = value {
            std::env::set_var(KQUANT_EXEC_ENV, value);
        }
        let mut got = Vec::new();
        assert_eq!(
            prepared_by(&kept, || got = computed(&kept, None)),
            1,
            "{value:?}"
        );
        assert_eq!(
            prepared_by(&kept, || drop(computed(&kept, None))),
            0,
            "{value:?}"
        );
        assert_eq!(
            got,
            computed(&runtime(container.path(), None), None),
            "{value:?}"
        );
        digests.push(kept.residency().unwrap().held.unwrap());
    }
    digests.sort();
    digests.dedup();
    assert_eq!(digests.len(), 2, "the setting names another execution");
}

/// A device whose arithmetic is never reached: residency is refused first.
struct Unreached;

impl larql_compute::backend::MatMul for Unreached {
    fn matmul(
        &self,
        _a: ndarray::ArrayView2<f32>,
        _b: ndarray::ArrayView2<f32>,
    ) -> ndarray::Array2<f32> {
        unreachable!("refused before any execution")
    }

    fn matmul_transb(
        &self,
        _a: ndarray::ArrayView2<f32>,
        _b: ndarray::ArrayView2<f32>,
    ) -> ndarray::Array2<f32> {
        unreachable!("refused before any execution")
    }
}

/// A backend that does not state the settings that change its values cannot
/// keep an image, so it never runs one prepared under other settings.
#[test]
fn a_backend_that_does_not_state_its_settings_is_refused_residency() {
    use larql_vindex::format::vindex3::opplan::exec::backend::WeightFormat;
    use larql_vindex::format::vindex3::opplan::exec::device::DevicePlanBackend;
    let container = container_with(miniature_glimmer);
    let device = DevicePlanBackend::new(Unreached, "resident-refusal", WeightFormat::F32);
    let mut runtime = Vindex3Runtime::open(container.path(), COMPONENT, device).unwrap();
    let why = runtime.stay_resident(UNLIMITED).unwrap_err().to_string();
    assert!(why.contains("cannot stay resident"), "{why}");
    assert_eq!(runtime.residency(), None, "nothing is kept");
}
