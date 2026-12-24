//! GPT-J as the architecture resolves it.

use crate::architectures::gptj::GPTJ_UNREAD_KEYS;
use crate::config::{
    Activation, FfnType, FinalNorm, NormTarget, NormType, PositionPolicy, SublayerOrder,
};
use crate::detect::*;

fn gptj(extra: serde_json::Value) -> Box<dyn crate::config::ModelArchitecture> {
    let mut config = serde_json::json!({
        "model_type": "gptj",
        "activation_function": "gelu_new",
        "n_embd": 32,
        "n_head": 4,
        "n_inner": null,
        "n_layer": 5,
        "n_positions": 512,
        "rotary_dim": 4,
        "vocab_size": 1024,
    });
    for (k, v) in extra.as_object().unwrap() {
        config[k] = v.clone();
    }
    detect_from_json(&config)
}

fn width(arch: &dyn crate::config::ModelArchitecture) -> usize {
    match arch.position_policy_for_layer(4) {
        PositionPolicy::InterleavedRope { theta, rotary_dim } => {
            assert_eq!(theta, 10_000.0);
            rotary_dim
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn gptj_rotates_adjacent_pairs_over_a_declared_width() {
    let arch = gptj(serde_json::json!({}));
    assert_eq!(arch.family(), "gptj");
    assert_eq!(width(&*arch), 4);
    let policy = arch.position_policy_for_layer(0);
    assert!(policy.is_rotary());
    assert_eq!(policy.rope_theta(), Some(10_000.0));
    // A width, not a share, and no scaled or multi-axis rotary.
    assert_eq!(policy.rotary_fraction(), None);
    assert_eq!(policy.declared_rope_type(), None);
    assert!(policy.yarn().is_none() && policy.llama3().is_none());
    assert!(policy.linear().is_none() && policy.mrope().is_none());
    assert_eq!(
        serde_json::to_value(policy).unwrap(),
        serde_json::json!({ "kind": "interleaved_rope", "theta": 10000.0, "rotary_dim": 4 })
    );

    // `null` is another path of the reference, not silence.
    assert_eq!(width(&*gptj(serde_json::json!({ "rotary_dim": null }))), 0);
    let silent = detect_from_json(&serde_json::json!({
        "model_type": "gptj", "n_embd": 4096, "n_head": 16, "n_layer": 28
    }));
    assert_eq!(width(&*silent), 64);
}

#[test]
fn gptj_reads_one_norm_twice_and_biases_its_untied_head() {
    let arch = gptj(serde_json::json!({}));
    let form = arch.block_form();
    assert_eq!(form.order, SublayerOrder::Parallel);
    assert_eq!(form.norm_target, NormTarget::Branch);
    assert_eq!(form.final_norm, FinalNorm::Present);
    assert!(form.shared_branch_norm);
    assert_eq!(arch.norm_type(), NormType::LayerNorm);
    assert_eq!(arch.norm_bias(), Some(true));
    assert_eq!(arch.norm_eps(), 1e-5);
    assert!(arch.output_head_bias());
    assert!(!arch.output_head_reuses_embedding());
    assert!(gptj(serde_json::json!({ "tie_word_embeddings": true })).output_head_reuses_embedding());
    assert_eq!(arch.attention_bias(), Some(false));
    assert_eq!(arch.ffn_bias(), Some(true));
    assert_eq!(arch.ffn_type(), FfnType::Standard);
    assert_eq!(arch.source_layout().buffers.len(), 2);
}

/// `hf-internal-testing/tiny-random-GPTJForCausalLM` declares a
/// `hidden_act` and an `intermediate_size` the model never reads.
#[test]
fn only_the_keys_the_model_reads_answer() {
    let arch = gptj(serde_json::json!({
        "hidden_act": "gelu", "intermediate_size": 37, "scale_attn_weights": false
    }));
    assert_eq!(arch.activation(), Activation::GeluTanh);
    assert_eq!(arch.config().intermediate_size, 128);
    assert_eq!(arch.config().scale_attn_weights, None);

    let declared = gptj(serde_json::json!({ "activation_function": "gelu", "n_inner": 48 }));
    assert_eq!(declared.activation(), Activation::Gelu);
    assert_eq!(declared.config().intermediate_size, 48);
    assert_eq!(
        gptj(serde_json::json!({ "activation_function": null })).activation(),
        Activation::GeluTanh
    );

    // Nested under a text config, the same keys are skipped; other
    // families go on reading them.
    let nested = detect_from_json(&serde_json::json!({ "text_config": {
        "model_type": "gptj", "n_embd": 32, "n_head": 4, "n_layer": 1, "hidden_act": "relu"
    }}));
    assert_eq!(nested.activation(), Activation::GeluTanh);
    assert_eq!(keys_family_never_reads("gptj"), GPTJ_UNREAD_KEYS);
    assert!(keys_family_never_reads("gpt2").is_empty());
    assert!(keys_family_never_reads("no_such_family").is_empty());
}
