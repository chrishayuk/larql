//! Real checkpoints held to Hugging Face over the whole vocabulary.
//! Ignored by default: it needs a checkpoint and the float64 reference
//! `scripts/hf_logprob_reference.py` records from it.
//!
//! ```sh
//! LARQL_PARITY_CHECKPOINT=<dir> LARQL_PARITY_REFERENCE=<dir> \
//!   cargo test --release -p larql-vindex --lib block_form::real -- --ignored --nocapture
//! ```

use std::path::{Path, PathBuf};

use super::common::encoded_from;
use crate::format::vindex3::opplan::exec::production::ProductionBackend;
use crate::format::vindex3::opplan::exec::reference::ReferenceBackend;

const CHECKPOINT_ENV: &str = "LARQL_PARITY_CHECKPOINT";
const REFERENCE_ENV: &str = "LARQL_PARITY_REFERENCE";
/// The largest drift allowed on any vocabulary entry: this, or a small
/// multiple of what Hugging Face's own f32 forward drifts by.
const TOLERANCE: f64 = 1e-4;
const HF_F32_MULTIPLE: f64 = 3.0;
/// The scalar reference executor runs the short prompt only.
const REFERENCE_TOKENS: usize = 32;

#[derive(serde::Deserialize)]
struct Reference {
    cases: Vec<Case>,
}

#[derive(serde::Deserialize)]
struct Case {
    name: String,
    tokens: Vec<u32>,
    hf_f32_drift: f64,
}

fn from_env(name: &str) -> PathBuf {
    std::env::var_os(name)
        .unwrap_or_else(|| panic!("set {name}"))
        .into()
}

fn log_softmax(logits: &[f32]) -> Vec<f64> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = logits
        .iter()
        .map(|&v| (f64::from(v) - f64::from(max)).exp())
        .sum();
    logits
        .iter()
        .map(|&v| f64::from(v) - f64::from(max) - sum.ln())
        .collect()
}

fn wanted(dir: &Path, case: &str) -> Vec<f64> {
    std::fs::read(dir.join(format!("{case}.f64")))
        .unwrap()
        .chunks_exact(8)
        .map(|b| f64::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

#[test]
#[ignore = "needs LARQL_PARITY_CHECKPOINT and LARQL_PARITY_REFERENCE"]
fn a_real_checkpoint_matches_hugging_face_over_the_whole_vocabulary() {
    let reference = from_env(REFERENCE_ENV);
    let run = encoded_from(&from_env(CHECKPOINT_ENV));
    let text = std::fs::read_to_string(reference.join("reference.json")).unwrap();
    let cases: Reference = serde_json::from_str(&text).unwrap();
    let mut failures = Vec::new();
    for case in &cases.cases {
        let want = wanted(&reference, &case.name);
        let allowed = TOLERANCE.max(HF_F32_MULTIPLE * case.hf_f32_drift);
        let production = ProductionBackend::new();
        let mut ways = vec![("production", run.batch(&production, &case.tokens))];
        let mut session = run.session(&production);
        let block = session.step_many(&case.tokens).unwrap();
        ways.push(("block", block.logits.unwrap()));
        if case.tokens.len() <= REFERENCE_TOKENS {
            ways.push(("reference", run.batch(&ReferenceBackend, &case.tokens)));
            let mut session = run.session(&production);
            let mut last = Vec::new();
            for &token in &case.tokens {
                last = session.step(token).unwrap().logits.unwrap();
            }
            ways.push(("decode", last));
        }
        for (way, logits) in ways {
            let got = log_softmax(&logits);
            // A model may declare more rows than its tokenizer uses; both
            // sides score every row.
            assert_eq!(got.len(), want.len());
            let drift = got
                .iter()
                .zip(&want)
                .map(|(g, w)| (g - w).abs())
                .fold(0.0, f64::max);
            println!(
                "{:>6} {way:>10}: max drift {drift:.3e} (allowed {allowed:.3e}, HF f32 {:.3e})",
                case.name, case.hf_f32_drift
            );
            if drift.is_nan() || drift > allowed {
                failures.push(format!("{} {way}: {drift:e}", case.name));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}
