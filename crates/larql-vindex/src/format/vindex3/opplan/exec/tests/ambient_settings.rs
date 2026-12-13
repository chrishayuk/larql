//! IDENTITY-002 I3: what the settings of the crate below can do to a V3 CPU
//! result. `SETTING_FATES` covers the settings `exec/` reads itself; the
//! executor also calls kernels in `larql-compute`, which has settings of its
//! own. This runs the executor with all of them set and compares the bits.

use std::path::{Path, PathBuf};
use std::process::Command;

use crate::format::vindex3::opplan::exec::prepared::ExecutionSlice;
use crate::format::vindex3::opplan::exec::production::ProductionBackend;
use crate::format::vindex3::opplan::exec::execute_slice_in;
use crate::format::vindex3::opplan::exec::kv::RowKvState;

use super::draft_slice::hybrid;

const CHILD_ENV: &str = "AMBIENT_SETTINGS_CHILD";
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
    if std::env::var(CHILD_ENV).is_err() {
        return;
    }
    let (_h, plan, store) = hybrid();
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

/// The child's logits with only `set` in its LARQL environment, and the
/// files it left in its working directory.
fn child(set: &[(&str, &str)]) -> (String, usize) {
    let cwd = tempfile::tempdir().unwrap();
    let mut cmd = Command::new(std::env::current_exe().unwrap());
    cmd.args([CHILD_TEST, "--exact", "--ignored", "--nocapture"])
        .current_dir(cwd.path())
        .env(CHILD_ENV, "1");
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

/// The fixture is f32, in a float and an integer arm. The K-quant kernels it
/// does not run have one setting, `LARQL_Q4K_ASM`, whose arms are bit-exact
/// by `larql-compute`'s `q8k_matvec_asm_matches_scalar_bit_exact` and
/// `q8k_gate_up_asm_matches_scalar_bit_exact`.
#[test]
fn no_setting_of_the_compute_crate_reaches_a_v3_cpu_result() {
    let names = compute_settings();
    for known in ["LARQL_NORM_EPS_OVERRIDE", "LARQL_Q4K_ASM"] {
        assert!(names.iter().any(|n| n == known), "the scan missed {known}");
    }
    let arms: [&[(&str, &str)]; 2] = [&[], &[("LARQL_CPU_ARITHMETIC", "q8xq8")]];
    let baselines = arms.map(|arm| child(arm).0);
    assert_ne!(
        baselines[0], baselines[1],
        "a setting that does change values has to be visible here"
    );
    for (arm, baseline) in arms.iter().zip(&baselines) {
        assert_eq!(child(arm).0, *baseline, "the child is deterministic");
        for value in VALUES {
            let mut set: Vec<(&str, &str)> = names.iter().map(|n| (n.as_str(), value)).collect();
            set.extend_from_slice(arm);
            let (logits, files) = child(&set);
            assert_eq!(
                logits, *baseline,
                "every compute setting at {value}, {arm:?}"
            );
            assert_eq!(files, 0, "a dump setting wrote files at {value}");
        }
    }
}
