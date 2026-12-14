//! IDENTITY-002 I3: what the settings of the crate below can do to a V3 CPU
//! result. `SETTING_FATES` covers the settings `exec/` reads itself; the
//! executor also calls kernels in `larql-compute`, which has settings of its
//! own. This runs the executor with all of them set and compares the bits.
//!
//! Two fixtures, because no one fixture reaches every kernel: the hybrid
//! runs the linear-attention and convolution kernels in f32, and the BF16
//! one has an output head whose bf16 image outgrows L2, the only kind of
//! operand the size policy makes compact and so the only kind the integer
//! arithmetic arms reach. The positive control is checked on the fixture it
//! can reach; on the other the same setting must change nothing.

use std::path::{Path, PathBuf};
use std::process::Command;

use crate::format::vindex3::opplan::exec::execute_slice_in;
use crate::format::vindex3::opplan::exec::kv::RowKvState;
use crate::format::vindex3::opplan::exec::prepared::ExecutionSlice;
use crate::format::vindex3::opplan::exec::production::ProductionBackend;

use crate::format::vindex3::fixtures::{bf16_container_with_vocab, DENSE_HIDDEN};
use crate::format::vindex3::inspect::inspect_container;
use crate::format::vindex3::opplan::exec::cpu::physical::compact_threshold_bytes;
use crate::format::vindex3::opplan::exec::operands::OperandStore;
use crate::format::vindex3::opplan::plan_component_ops;

use super::draft_slice::hybrid;

/// Names the fixture the child runs: [`HYBRID`] or [`STREAMING_HEAD`].
const CHILD_ENV: &str = "AMBIENT_SETTINGS_CHILD";
const HYBRID: &str = "hybrid";
const STREAMING_HEAD: &str = "streaming-head";
const BF16_BYTES: usize = 2;
const CHILD_TEST: &str = "format::vindex3::opplan::exec::tests::ambient_settings::ambient_child";
const LOGITS_MARK: &str = "AMBIENT_LOGITS=";
const PREFIX: &str = "LARQL_";
/// Between them these turn on a flag that is off, turn off one that is on,
/// and give a numeric setting a value that is not its default.
const VALUES: [&str; 3] = ["0", "1", "7"];

/// Every `LARQL_…` name in `larql-compute`'s source.
fn compute_settings() -> Vec<String> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../larql-compute/src");
    let mut names = Vec::new();
    let mut stack: Vec<PathBuf> = vec![root];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|e| e == "rs") {
                let source = std::fs::read_to_string(&path).unwrap();
                names.extend(
                    source
                        .split('"')
                        .filter(|s| s.len() > PREFIX.len() && s.starts_with(PREFIX))
                        .filter(|s| s.bytes().all(|b| b == b'_' || b.is_ascii_alphanumeric()))
                        .map(str::to_string),
                );
            }
        }
    }
    names.sort();
    names.dedup();
    names
}

#[test]
#[ignore = "run by no_setting_of_the_compute_crate_reaches_a_v3_cpu_result"]
fn ambient_child() {
    let Ok(fixture) = std::env::var(CHILD_ENV) else {
        return;
    };
    let (_h, plan, store) = match fixture.as_str() {
        HYBRID => hybrid(),
        STREAMING_HEAD => streaming_head(),
        other => panic!("no fixture is called {other}"),
    };
    let trace = execute_slice_in(
        &plan,
        &store,
        &[1, 0, 2, 1, 0],
        &ProductionBackend::new(),
        ExecutionSlice::Full,
        Box::new(RowKvState::default()),
    )
    .unwrap();
    let bits: Vec<String> = trace
        .logits
        .iter()
        .flatten()
        .map(|v| format!("{:08x}", v.to_bits()))
        .collect();
    assert!(!bits.is_empty());
    println!("{LOGITS_MARK}{}", bits.concat());
}

/// The BF16 fixture with just enough output rows that the head's bf16 image
/// is at least this machine's compaction threshold.
fn streaming_head() -> (
    tempfile::TempDir,
    crate::format::vindex3::opplan::ComponentOpPlan,
    OperandStore,
) {
    let vocab = compact_threshold_bytes().div_ceil(BF16_BYTES * DENSE_HIDDEN);
    let work = tempfile::tempdir().unwrap();
    let container = bf16_container_with_vocab(work.path(), vocab);
    let inspection = inspect_container(&container, false).unwrap();
    let component = inspection
        .graph
        .primary_text_component()
        .unwrap()
        .id
        .clone();
    let outcome = plan_component_ops(&inspection, &container, &component).unwrap();
    let store = OperandStore::open(&container, &inspection).unwrap();
    (work, outcome.plan.unwrap(), store)
}

/// The child's logits on `fixture` with only `set` in its LARQL
/// environment, and the files it left in its working directory.
fn child(fixture: &str, set: &[(&str, &str)]) -> (String, usize) {
    let cwd = tempfile::tempdir().unwrap();
    let mut cmd = Command::new(std::env::current_exe().unwrap());
    cmd.args([CHILD_TEST, "--exact", "--ignored", "--nocapture"])
        .current_dir(cwd.path())
        .env(CHILD_ENV, fixture);
    for (name, _) in std::env::vars().filter(|(name, _)| name.starts_with(PREFIX)) {
        cmd.env_remove(name);
    }
    cmd.envs(set.iter().copied());
    let out = cmd.output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let logits = stdout
        .lines()
        .find_map(|l| l.split_once(LOGITS_MARK).map(|(_, v)| v.to_string()))
        .unwrap_or_else(|| {
            panic!(
                "the child printed no logits: {stdout}\n{}",
                String::from_utf8_lossy(&out.stderr)
            )
        });
    (logits, std::fs::read_dir(cwd.path()).unwrap().count())
}

/// The K-quant kernels neither fixture runs have one setting,
/// `LARQL_Q4K_ASM`, whose arms are bit-exact by `larql-compute`'s
/// `q8k_matvec_asm_matches_scalar_bit_exact` and
/// `q8k_gate_up_asm_matches_scalar_bit_exact`.
#[test]
fn no_setting_of_the_compute_crate_reaches_a_v3_cpu_result() {
    let names = compute_settings();
    for known in ["LARQL_NORM_EPS_OVERRIDE", "LARQL_Q4K_ASM"] {
        assert!(names.iter().any(|n| n == known), "the scan missed {known}");
    }
    let arms: [&[(&str, &str)]; 2] = [&[], &[("LARQL_CPU_ARITHMETIC", "q8xq8")]];
    for fixture in [HYBRID, STREAMING_HEAD] {
        let baselines = arms.map(|arm| child(fixture, arm).0);
        if fixture == STREAMING_HEAD {
            assert_ne!(
                baselines[0], baselines[1],
                "a setting that does change values has to be visible here"
            );
        } else {
            assert_eq!(
                baselines[0], baselines[1],
                "the arithmetic arm reaches no operand that fits L2"
            );
        }
        for (arm, baseline) in arms.iter().zip(&baselines) {
            assert_eq!(
                child(fixture, arm).0,
                *baseline,
                "the child is deterministic"
            );
            for value in VALUES {
                let mut set: Vec<(&str, &str)> =
                    names.iter().map(|n| (n.as_str(), value)).collect();
                set.extend_from_slice(arm);
                let (logits, files) = child(fixture, &set);
                assert_eq!(
                    logits, *baseline,
                    "every compute setting at {value}, {arm:?}, on {fixture}"
                );
                assert_eq!(
                    files, 0,
                    "a dump setting wrote files at {value} on {fixture}"
                );
            }
        }
    }
}
