//! BLOOM as the architecture resolves it, from the released configs' keys.

use crate::config::{
    Activation, FfnType, FusedOrder, InputPositionEncoding, NormType, PositionPolicy,
};
use crate::detect::*;

/// `bigscience/bloom-560m`'s config.
fn bloom(extra: serde_json::Value) -> Box<dyn crate::config::ModelArchitecture> {
    let mut config = serde_json::json!({
        "model_type": "bloom",
        "apply_residual_connection_post_layernorm": false,
        "layer_norm_epsilon": 1e-5,
        "n_embed": 1024,
        "n_inner": null,
        "n_layer": 24,
        "num_attention_heads": 16,
        "vocab_size": 250880,
    });
    for (k, v) in extra.as_object().unwrap() {
        config[k] = v.clone();
    }
    detect_from_json(&config)
}

#[test]
fn bloom_reads_its_topology_from_the_megatron_spellings() {
    let arch = bloom(serde_json::json!({}));
    assert_eq!(arch.family(), "bloom");
    let cfg = arch.config();
    assert_eq!(
        (
            cfg.num_layers,
            cfg.num_q_heads,
            cfg.hidden_size,
            cfg.head_dim
        ),
        (24, 16, 1024, 64)
    );
    // No key states the width; the MLP is always four times the stack's.
    assert_eq!(cfg.intermediate_size, 4096);
}

/// Neither a rotation nor a table: a family with no key for its position
/// scheme must not fall through to the parser's default rotary base.
#[test]
fn bloom_positions_by_alibi_and_nothing_else() {
    let arch = bloom(serde_json::json!({}));
    let policy = arch.position_policy_for_layer(23);
    assert_eq!(policy, PositionPolicy::Alibi);
    assert!(!policy.is_rotary());
    assert_eq!(policy.rope_theta(), None);
    assert_eq!(policy.rotary_fraction(), None);
    assert!(policy.yarn().is_none() && policy.llama3().is_none());
    assert!(policy.linear().is_none() && policy.mrope().is_none());
    assert_eq!(
        arch.input_position_encoding(),
        None::<InputPositionEncoding>
    );
    let written = serde_json::to_value(policy).unwrap();
    assert_eq!(written, serde_json::json!({ "kind": "alibi" }));
}

#[test]
fn bloom_norms_its_embeddings_with_a_weight_and_a_bias() {
    let arch = bloom(serde_json::json!({ "layer_norm_epsilon": 1e-6 }));
    let norm = arch.embedding_norm().unwrap();
    assert_eq!((norm.kind, norm.affine), (NormType::LayerNorm, true));
    assert_eq!(norm.eps, arch.pre_norm_spec().eps);
    assert_eq!(bloom(serde_json::json!({})).norm_eps(), 1e-5);

    // The weightless form keeps the bytes it always had.
    let weightless = crate::config::EmbeddingNorm {
        affine: false,
        ..norm
    };
    let written = serde_json::to_value(weightless).unwrap();
    assert!(written.get("affine").is_none());
    assert_eq!(
        serde_json::from_value::<crate::config::EmbeddingNorm>(written).unwrap(),
        weightless
    );
}

#[test]
fn bloom_is_biased_throughout_and_fuses_qkv_inside_each_head() {
    let arch = bloom(serde_json::json!({}));
    assert_eq!(arch.norm_type(), NormType::LayerNorm);
    assert_eq!(arch.norm_bias(), Some(true));
    assert_eq!(arch.attention_bias(), Some(true));
    assert_eq!(arch.ffn_bias(), Some(true));
    assert_eq!(arch.ffn_type(), FfnType::Standard);
    assert_eq!(arch.activation(), Activation::GeluTanh);
    assert!(arch.block_form().is_default());
    assert!(arch.output_head_reuses_embedding());
    let layout = arch.source_layout();
    let [fused] = layout.fused else {
        panic!("one fused projection: {layout:?}")
    };
    assert_eq!(fused.module, "self_attention.query_key_value");
    assert_eq!(fused.order, FusedOrder::PerHead);
}
