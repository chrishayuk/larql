//! Gemma 1's `hidden_act: "gelu"`: read as the tanh form, recorded, and
//! accepted from that key alone.

use super::*;
use crate::format::vindex3::plan::SystemPlan;

const TANH: &str = "gelu_pytorch_tanh";
const EXACT: &str = "gelu";

fn plan_as(model_type: &str, activation: &[(&str, &str)]) -> SystemPlan {
    let dir = tempfile::tempdir().unwrap();
    let mut config = known_dense_config();
    config["model_type"] = model_type.into();
    for (key, word) in activation {
        config[*key] = (*word).into();
    }
    plan_system(&[(
        "target-artifact".to_string(),
        known_dense_with_config(dir.path(), config),
    )])
}

/// `(declared, resolved)` agree for `leaf`.
fn agrees(plan: &SystemPlan, leaf: &str) -> bool {
    let findings: Vec<_> = plan
        .artifacts
        .iter()
        .flat_map(|a| a.findings.iter().cloned())
        .collect();
    let finding = carriage_finding_for(&findings, leaf);
    finding.category != FindingCategory::Mismatched
}

#[test]
fn the_legacy_word_is_carried_for_gemma1_only() {
    assert!(agrees(
        &plan_as("gemma", &[("hidden_act", EXACT)]),
        "hidden_act"
    ));
    // Control: a different word on the same key still disagrees.
    assert!(!agrees(
        &plan_as("gemma", &[("hidden_act", "silu")]),
        "hidden_act"
    ));
}

/// `hidden_activation` states the activation literally, so an exact GELU
/// there contradicts what runs — alone, or beside the legacy key.
#[test]
fn an_exact_hidden_activation_is_refused() {
    let leaf = "hidden_activation";
    assert!(agrees(&plan_as("gemma", &[(leaf, TANH)]), leaf));
    assert!(!agrees(&plan_as("gemma", &[(leaf, EXACT)]), leaf));
    let both = plan_as("gemma", &[("hidden_act", EXACT), (leaf, EXACT)]);
    assert!(!agrees(&both, leaf));
}
