//! GPT-NeoX as the architecture resolves it, from Pythia's config keys.

use crate::config::{
    Activation, BufferKind, FfnType, FinalNorm, FusedOrder, NormTarget, NormType, PositionPolicy,
    RotaryFrequencyBasis, SublayerOrder,
};
use crate::detect::*;

fn neox(extra: serde_json::Value) -> Box<dyn crate::config::ModelArchitecture> {
    let mut config = serde_json::json!({
        "model_type": "gpt_neox",
        "hidden_act": "gelu",
        "hidden_size": 512,
        "intermediate_size": 2048,
        "layer_norm_eps": 1e-5,
        "max_position_embeddings": 2048,
        "num_attention_heads": 8,
        "num_hidden_layers": 6,
        "rotary_emb_base": 20000,
        "rotary_pct": 0.5,
        "tie_word_embeddings": false,
        "use_parallel_residual": true,
        "vocab_size": 50304,
    });
    for (k, v) in extra.as_object().unwrap() {
        config[k] = v.clone();
    }
    detect_from_json(&config)
}

fn partial(theta: f64, rotary_fraction: f64) -> PositionPolicy {
    PositionPolicy::PartialRope {
        theta,
        rotary_fraction,
        basis: RotaryFrequencyBasis::RotaryWidth,
    }
}

#[test]
fn neox_reads_its_own_rotary_spellings() {
    let arch = neox(serde_json::json!({}));
    assert_eq!(arch.family(), "gpt_neox");
    assert!(arch.config().declares_rotary);
    assert_eq!(arch.position_policy_for_layer(0), partial(20000.0, 0.5));
}

/// A silent config runs the class defaults, one of which is a PARTIAL
/// rotary and one a PARALLEL block.
#[test]
fn a_silent_neox_config_runs_the_class_defaults() {
    let arch = neox(serde_json::json!({
        "rotary_pct": null, "rotary_emb_base": null, "use_parallel_residual": null,
        "hidden_act": null, "layer_norm_eps": null, "tie_word_embeddings": null,
    }));
    assert_eq!(arch.position_policy_for_layer(5), partial(10000.0, 0.25));
    assert_eq!(arch.block_form().order, SublayerOrder::Parallel);
    assert_eq!(arch.activation(), Activation::Gelu);
    assert_eq!(arch.norm_eps(), 1e-5);
    assert!(!arch.output_head_reuses_embedding());
}

#[test]
fn neox_branch_order_is_the_declaration() {
    let form = neox(serde_json::json!({})).block_form();
    assert_eq!(form.order, SublayerOrder::Parallel);
    assert_eq!(form.norm_target, NormTarget::Branch);
    assert_eq!(form.final_norm, FinalNorm::Present);
    let sequential = neox(serde_json::json!({ "use_parallel_residual": false }));
    assert!(sequential.block_form().is_default());
    // The key means the same thing on a family that does not default it.
    let mut llama = serde_json::json!({
        "model_type": "llama", "hidden_size": 64, "num_hidden_layers": 1,
        "num_attention_heads": 4, "intermediate_size": 128,
    });
    assert!(detect_from_json(&llama).block_form().is_default());
    llama["use_parallel_residual"] = serde_json::json!(true);
    let order = detect_from_json(&llama).block_form().order;
    assert_eq!(order, SublayerOrder::Parallel);
}

#[test]
fn neox_is_biased_with_an_exact_gelu_and_an_untied_head() {
    let arch = neox(serde_json::json!({}));
    assert_eq!(arch.activation(), Activation::Gelu);
    assert_eq!(arch.ffn_type(), FfnType::Standard);
    assert_eq!(arch.norm_type(), NormType::LayerNorm);
    assert_eq!(arch.norm_bias(), Some(true));
    assert_eq!(arch.ffn_bias(), Some(true));
    assert_eq!(arch.attention_bias(), Some(true));
    assert!(!arch.output_head_reuses_embedding());
    let unbiased = neox(serde_json::json!({ "attention_bias": false }));
    assert_eq!(unbiased.attention_bias(), Some(false));
}

#[test]
fn neox_fuses_per_head_and_names_three_buffers() {
    let layout = neox(serde_json::json!({})).source_layout();
    assert_eq!(layout.fused[0].order, FusedOrder::PerHead);
    assert!(layout.input_major.is_empty());
    let kinds: Vec<_> = layout.buffers.iter().map(|b| b.kind).collect();
    assert_eq!(
        kinds,
        [
            BufferKind::CausalMask,
            BufferKind::MaskFill,
            BufferKind::RotaryFrequencies
        ]
    );
}
