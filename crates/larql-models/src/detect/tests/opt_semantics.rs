//! OPT as the architecture resolves it, from the released configs' keys.

use crate::config::{
    Activation, ActivationDeclaration, FfnType, FinalNorm, InputPositionEncoding, NormTarget,
    NormType, PositionPolicy,
};
use crate::detect::*;

/// `facebook/opt-125m`'s config.
fn opt(extra: serde_json::Value) -> Box<dyn crate::config::ModelArchitecture> {
    let mut config = serde_json::json!({
        "model_type": "opt",
        "_remove_final_layer_norm": false,
        "activation_function": "relu",
        "do_layer_norm_before": true,
        "ffn_dim": 3072,
        "hidden_size": 768,
        "max_position_embeddings": 2048,
        "num_attention_heads": 12,
        "num_hidden_layers": 12,
        "vocab_size": 50272,
        "word_embed_proj_dim": 768,
    });
    for (k, v) in extra.as_object().unwrap() {
        config[k] = v.clone();
    }
    detect_from_json(&config)
}

#[test]
fn opt_reads_its_topology_and_a_position_table_that_starts_two_rows_late() {
    let arch = opt(serde_json::json!({}));
    assert_eq!(arch.family(), "opt");
    let cfg = arch.config();
    assert_eq!(
        (cfg.num_layers, cfg.num_q_heads, cfg.head_dim),
        (12, 12, 64)
    );
    assert_eq!(cfg.intermediate_size, 3072);
    assert_eq!(cfg.word_embed_proj_dim, Some(768));
    assert_eq!(arch.position_policy_for_layer(0), PositionPolicy::None);
    let encoding = arch.input_position_encoding().unwrap();
    assert_eq!(
        encoding,
        InputPositionEncoding::LearnedAbsolute {
            max_positions: 2048,
            row_offset: 2
        }
    );
    assert_eq!(
        (encoding.max_positions(), encoding.table_rows()),
        (2048, 2050)
    );
}

/// The offset is written when there is one, and a table without one keeps
/// the bytes it always had.
#[test]
fn only_a_shifted_table_states_its_offset() {
    let written = |max_positions, row_offset| {
        serde_json::to_value(InputPositionEncoding::LearnedAbsolute {
            max_positions,
            row_offset,
        })
        .unwrap()
    };
    let plain = serde_json::json!({ "kind": "learned_absolute", "max_positions": 8 });
    assert_eq!(written(8, 0), plain);
    assert_eq!(written(8, 2)["row_offset"], 2);
    let read: InputPositionEncoding = serde_json::from_value(plain).unwrap();
    assert_eq!(read.row_offset(), 0);
    let absurd = InputPositionEncoding::LearnedAbsolute {
        max_positions: usize::MAX,
        row_offset: 2,
    };
    assert_eq!(absurd.table_rows(), usize::MAX);
}

#[test]
fn opt_declares_which_block_it_runs() {
    assert!(opt(serde_json::json!({})).block_form().is_default());
    let silent = serde_json::json!({
        "do_layer_norm_before": null, "_remove_final_layer_norm": null,
    });
    assert!(opt(silent).block_form().is_default());

    // The 350M checkpoint.
    let after = opt(serde_json::json!({ "do_layer_norm_before": false })).block_form();
    assert_eq!(after.norm_target, NormTarget::Carrier);
    assert_eq!(after.final_norm, FinalNorm::Absent);

    let removed = opt(serde_json::json!({ "_remove_final_layer_norm": true })).block_form();
    assert_eq!(removed.norm_target, NormTarget::Branch);
    assert_eq!(removed.final_norm, FinalNorm::Absent);
}

#[test]
fn opt_is_biased_layer_norm_and_relu_unless_it_says_otherwise() {
    let arch = opt(serde_json::json!({ "activation_function": null }));
    assert_eq!(arch.norm_type(), NormType::LayerNorm);
    assert_eq!(arch.norm_eps(), 1e-5);
    assert_eq!(arch.norm_bias(), Some(true));
    assert_eq!(arch.attention_bias(), Some(true));
    assert_eq!(arch.ffn_bias(), Some(true));
    assert_eq!(arch.ffn_type(), FfnType::Standard);
    assert_eq!(arch.activation(), Activation::Relu);
    assert!(arch.output_head_reuses_embedding());

    let bare = opt(serde_json::json!({ "enable_bias": false }));
    assert_eq!(bare.attention_bias(), Some(false));
    assert_eq!(bare.ffn_bias(), Some(false));

    let unknown = opt(serde_json::json!({ "activation_function": "mystery" }));
    assert_eq!(
        unknown.activation_declaration(),
        ActivationDeclaration::Unjudged("mystery".to_string())
    );
}
