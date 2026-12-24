//! Gemma 1's activation, from the keys the released configs carry.

use crate::config::Activation;
use crate::detect::*;

fn gemma1(extra: serde_json::Value) -> Box<dyn crate::config::ModelArchitecture> {
    let mut config = serde_json::json!({
        "model_type": "gemma",
        "head_dim": 256,
        "hidden_size": 2048,
        "intermediate_size": 16384,
        "num_attention_heads": 8,
        "num_hidden_layers": 18,
        "num_key_value_heads": 1,
        "rms_norm_eps": 1e-6,
        "vocab_size": 256000,
    });
    for (k, v) in extra.as_object().unwrap() {
        config[k] = v.clone();
    }
    detect_from_json(&config)
}

/// The original releases say `gelu` and mean the tanh form. The word is
/// kept, so the reading is visible as one.
#[test]
fn the_legacy_word_runs_the_tanh_form_and_is_recorded() {
    let arch = gemma1(serde_json::json!({ "hidden_act": "gelu" }));
    assert_eq!(arch.activation(), Activation::GeluTanh);
    assert_eq!(arch.legacy_activation_word(), Some("gelu"));
}

/// Gemma 1.1 states the tanh form, so nothing is reinterpreted.
#[test]
fn a_literal_or_absent_word_records_nothing() {
    for config in [
        serde_json::json!({ "hidden_activation": "gelu_pytorch_tanh" }),
        serde_json::json!({ "hidden_act": "gelu_pytorch_tanh" }),
        serde_json::json!({}),
    ] {
        let arch = gemma1(config);
        assert_eq!(arch.activation(), Activation::GeluTanh);
        assert_eq!(arch.legacy_activation_word(), None);
    }
}

/// The reading is Gemma 1's alone.
#[test]
fn another_family_means_what_it_says() {
    let llama = detect_from_json(&serde_json::json!({
        "model_type": "llama", "hidden_act": "gelu", "hidden_size": 64,
        "num_hidden_layers": 2, "intermediate_size": 256, "num_attention_heads": 8,
    }));
    assert_eq!(llama.activation(), Activation::Gelu);
    assert_eq!(llama.legacy_activation_word(), None);
}
