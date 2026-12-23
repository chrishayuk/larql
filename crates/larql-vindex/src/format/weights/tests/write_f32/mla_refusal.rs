//! The f32 layout refuses multi-head latent attention.

use super::*;

#[test]
fn mla_projections_are_refused_rather_than_flattened_without_their_norms() {
    // DeepSeek-V2-style geometry, tiny: 2 Q heads over 1 KV head.
    const MLA_HIDDEN: usize = 8;
    const QK_NOPE: usize = 2;
    const QK_ROPE: usize = 2;
    const V_HEAD: usize = 2;
    const KV_LORA: usize = 4;
    const Q_LORA: usize = 4;
    const QK_HD: usize = QK_NOPE + QK_ROPE;

    let tmp = tempfile::tempdir().unwrap();
    let mut weights = empty_model_weights(&serde_json::json!({
        "model_type": "deepseek_v2",
        "hidden_size": MLA_HIDDEN,
        "num_hidden_layers": 1,
        "intermediate_size": MLA_HIDDEN,
        "num_attention_heads": NUM_Q_HEADS,
        "num_key_value_heads": NUM_KV_HEADS,
        "head_dim": QK_HD,
        "kv_lora_rank": KV_LORA,
        "q_lora_rank": Q_LORA,
        "qk_nope_head_dim": QK_NOPE,
        "qk_rope_head_dim": QK_ROPE,
        "v_head_dim": V_HEAD,
        "vocab_size": VOCAB,
    }));
    assert!(weights.arch.uses_mla(), "fixture must exercise MLA");
    let inserts = [
        (
            weights.arch.mla_kv_a_key(0).unwrap(),
            fill(KV_LORA + QK_ROPE, MLA_HIDDEN, 1.0),
        ),
        (
            weights.arch.mla_kv_b_key(0).unwrap(),
            fill(NUM_KV_HEADS * (QK_NOPE + V_HEAD), KV_LORA, 2.0),
        ),
        (
            weights.arch.mla_q_a_key(0).unwrap(),
            fill(Q_LORA, MLA_HIDDEN, 3.0),
        ),
        (
            weights.arch.mla_q_b_key(0).unwrap(),
            fill(NUM_Q_HEADS * QK_HD, Q_LORA, 4.0),
        ),
        (
            weights.arch.attn_o_key(0),
            fill(MLA_HIDDEN, NUM_Q_HEADS * V_HEAD, 5.0),
        ),
    ];
    for (key, t) in inserts {
        weights.tensors.insert(key, t.into_shared());
    }

    write_vindex_scaffolding(tmp.path(), &qwen2_model_weights());
    let opts = WriteWeightsOptions {
        level: crate::ExtractLevel::Attention,
        ..Default::default()
    };
    let err = write_model_weights_with_opts(&weights, tmp.path(), &mut SilentBuildCallbacks, opts)
        .unwrap_err();
    assert!(err.to_string().contains("larql vindex3 encode"), "{err}");
    assert!(
        !tmp.path().join(ATTN_WEIGHTS_BIN).exists(),
        "a refused write must leave no attention file"
    );
}
