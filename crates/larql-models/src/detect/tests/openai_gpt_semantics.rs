//! GPT-1 as the architecture resolves it, from the released config's keys.

use crate::config::{
    Activation, ActivationDeclaration, FfnType, FinalNorm, FusedOrder, InputPositionEncoding,
    NormTarget, NormType, PositionPolicy, SublayerOrder,
};
use crate::detect::*;

fn gpt1(extra: serde_json::Value) -> Box<dyn crate::config::ModelArchitecture> {
    let mut config = serde_json::json!({
        "model_type": "openai-gpt",
        "afn": "gelu",
        "n_ctx": 512,
        "n_embd": 768,
        "n_head": 12,
        "n_layer": 12,
        "n_positions": 512,
        "layer_norm_epsilon": 1e-5,
        "vocab_size": 40478,
    });
    for (k, v) in extra.as_object().unwrap() {
        config[k] = v.clone();
    }
    detect_from_json(&config)
}

#[test]
fn gpt1_reads_its_topology_and_learned_positions() {
    let arch = gpt1(serde_json::json!({}));
    assert_eq!(arch.family(), "openai-gpt");
    let cfg = arch.config();
    assert_eq!(
        (cfg.num_layers, cfg.num_q_heads, cfg.head_dim),
        (12, 12, 64)
    );
    assert_eq!(cfg.intermediate_size, 3072);
    assert_eq!(arch.position_policy_for_layer(0), PositionPolicy::None);
    assert_eq!(
        arch.input_position_encoding(),
        Some(InputPositionEncoding::LearnedAbsolute {
            max_positions: 512,
            row_offset: 0
        })
    );
}

#[test]
fn gpt1_normalises_the_carrier_and_has_no_final_norm() {
    let form = gpt1(serde_json::json!({})).block_form();
    assert_eq!(form.norm_target, NormTarget::Carrier);
    assert_eq!(form.final_norm, FinalNorm::Absent);
    assert_eq!(form.order, SublayerOrder::Sequential);
    // GPT-2 ships the same tensors and declares none of it.
    let gpt2 = detect_from_json(&serde_json::json!({
        "model_type": "gpt2", "n_embd": 64, "n_head": 4, "n_layer": 2, "n_positions": 32,
    }));
    assert!(gpt2.block_form().is_default());
}

/// `afn: "gelu"` is the tanh approximation; `hidden_act: "gelu"` is not.
#[test]
fn gpt1s_gelu_is_the_tanh_approximation() {
    assert_eq!(
        gpt1(serde_json::json!({})).activation(),
        Activation::GeluTanh
    );
    let relu = gpt1(serde_json::json!({ "afn": "relu" }));
    assert_eq!(relu.activation(), Activation::Relu);
    let silent = gpt1(serde_json::json!({ "afn": null }));
    assert_eq!(silent.activation(), Activation::GeluTanh);
}

/// A word neither table knows is carried as written, never defaulted.
#[test]
fn an_afn_no_table_knows_stays_unjudged() {
    let arch = gpt1(serde_json::json!({ "afn": "mystery" }));
    assert_eq!(
        arch.activation_declaration(),
        ActivationDeclaration::Unjudged("mystery".to_string())
    );
}

#[test]
fn gpt1_is_biased_everywhere_and_stored_as_conv1d() {
    let arch = gpt1(serde_json::json!({ "layer_norm_epsilon": null }));
    assert_eq!(arch.norm_type(), NormType::LayerNorm);
    assert_eq!(arch.norm_eps(), 1e-5);
    assert_eq!(arch.norm_bias(), Some(true));
    assert_eq!(arch.attention_bias(), Some(true));
    assert_eq!(arch.ffn_bias(), Some(true));
    assert_eq!(arch.ffn_type(), FfnType::Standard);
    assert!(arch.output_head_reuses_embedding());
    let layout = arch.source_layout();
    assert_eq!(layout.fused[0].order, FusedOrder::Blocks);
    assert_eq!(layout.input_major.len(), 4);
    assert_eq!(layout.buffers.len(), 1);
}
