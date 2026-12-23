//! The converter's value rewrites come back off: norm offsets, and the Q/K row
//! interleave.

use super::*;

/// What a norm weight held in the checkpoint.
const LEARNED: [f32; 2] = [-0.25, 0.5];

fn learned_norm(offset: f32) -> Vec<f32> {
    LEARNED
        .iter()
        .cycle()
        .take(HIDDEN)
        .map(|w| w + offset)
        .collect()
}

/// Gemma learns `w` and applies `1 + w`; the converter stores `1 + w`. The
/// architecture adds the one again, so loading must give back `w`.
#[test]
fn gemma_norms_load_as_the_checkpoint_stored_them() {
    let two_norms: &[&str] = &["attn_norm", "ffn_norm"];
    let four_norms: &[&str] = &[
        "attn_norm",
        "post_attention_norm",
        "ffn_norm",
        "post_ffw_norm",
    ];
    for (architecture, block_norms) in [
        ("gemma", two_norms),
        ("gemma2", four_norms),
        ("gemma3", four_norms),
    ] {
        let mut model = ConvertedModel::new(architecture);
        for norm in block_norms {
            model.vector(&format!("blk.0.{norm}.weight"), &learned_norm(1.0));
        }
        if architecture == "gemma3" {
            for norm in ["attn_q_norm", "attn_k_norm"] {
                model.vector(&format!("blk.0.{norm}.weight"), &[1.25; HEAD_DIM]);
            }
        }
        let weights = model.load().unwrap();
        let arch = &*weights.arch;
        assert_eq!(arch.norm_weight_offset(), 1.0, "{architecture}");

        let mut keys = vec![
            arch.input_layernorm_key(0),
            arch.post_attention_layernorm_key(0),
        ];
        keys.extend(arch.pre_feedforward_layernorm_key(0));
        keys.extend(arch.post_feedforward_layernorm_key(0));
        assert_eq!(keys.len(), block_norms.len(), "{architecture}");
        for key in keys {
            assert_eq!(
                weights.vectors[&key],
                learned_norm(0.0),
                "{architecture} {key}"
            );
        }
        // The fixture's final norm is all ones: a learned weight of zero.
        assert_eq!(weights.vectors[arch.final_norm_key()], [0.0; HIDDEN]);
        if architecture == "gemma3" {
            for key in [arch.attn_q_norm_key(0), arch.attn_k_norm_key(0)] {
                assert_eq!(weights.vectors[&key.unwrap()], [0.25; HEAD_DIM]);
            }
        }
    }
}

#[test]
fn a_family_without_an_offset_keeps_its_norms() {
    let mut model = ConvertedModel::new("llama");
    model.vector("blk.0.attn_norm.weight", &learned_norm(1.0));
    let weights = model.load().unwrap();
    assert_eq!(
        weights.vectors["layers.0.input_layernorm.weight"],
        learned_norm(1.0)
    );
}

/// HF row numbers in the order `LlamaModel.permute` writes them, for one head
/// of three rotary pairs: `reshape(2, 3).swapaxes(0, 1)`.
const INTERLEAVED_HEAD: [usize; HEAD_DIM] = [0, 3, 1, 4, 2, 5];

fn interleaved_rows(heads: usize) -> Vec<f32> {
    (0..heads)
        .flat_map(|head| INTERLEAVED_HEAD.map(|row| (head * HEAD_DIM + row) as f32))
        .collect()
}

fn in_order(rows: usize) -> Vec<f32> {
    (0..rows).map(|row| row as f32).collect()
}

/// A model whose Q/K rows are numbered, in the given file order.
fn numbered_qk(architecture: &'static str, kv_heads: usize, interleaved: bool) -> ConvertedModel {
    let rows = |heads: usize| {
        if interleaved {
            interleaved_rows(heads)
        } else {
            in_order(heads * HEAD_DIM)
        }
    };
    let mut model = ConvertedModel::metadata_only(architecture, kv_heads);
    model
        .matrix("token_embd.weight", HIDDEN, &[0.5; VOCAB])
        .matrix("blk.0.attn_q.weight", HIDDEN, &rows(HEADS))
        .matrix("blk.0.attn_k.weight", HIDDEN, &rows(kv_heads));
    model
}

fn first_column(weights: &ModelWeights, key: &str) -> Vec<f32> {
    weights.tensors[key].column(0).to_vec()
}

#[test]
fn interleaved_qk_rows_return_to_hf_order() {
    for architecture in ["llama", "granite", "deepseek"] {
        let weights = numbered_qk(architecture, KV_HEADS, true).load().unwrap();
        let arch = &*weights.arch;
        assert_eq!(
            first_column(&weights, &arch.attn_q_key(0)),
            in_order(HEADS * HEAD_DIM),
            "{architecture} q"
        );
        // Grouped by the KV head count, not the query one.
        assert_eq!(
            first_column(&weights, &arch.attn_k_key(0)),
            in_order(KV_HEADS * HEAD_DIM),
            "{architecture} k"
        );
    }
}

#[test]
fn architectures_the_converter_does_not_permute_are_left_alone() {
    for architecture in ["qwen2", "qwen3", "gemma2"] {
        let weights = numbered_qk(architecture, KV_HEADS, false).load().unwrap();
        let arch = &*weights.arch;
        assert_eq!(
            first_column(&weights, &arch.attn_q_key(0)),
            in_order(HEADS * HEAD_DIM),
            "{architecture}"
        );
    }
}

/// Baichuan's converter permutes K by a formula that only agrees with the
/// query one when the head counts match.
#[test]
fn baichuan_rows_are_restored_for_equal_heads_and_refused_otherwise() {
    let weights = numbered_qk("baichuan", HEADS, true).load().unwrap();
    assert_eq!(
        first_column(&weights, &weights.arch.attn_k_key(0)),
        in_order(HEADS * HEAD_DIM)
    );
    let refusal = numbered_qk("baichuan", KV_HEADS, true).refusal();
    assert!(
        refusal.contains("baichuan") && refusal.contains("2 key/value heads"),
        "{refusal}"
    );
}

#[test]
fn interleaved_rows_cannot_be_kept_as_quantised_bytes() {
    let (_dir, path) = numbered_qk("llama", KV_HEADS, true).save();
    let err = load_gguf_keep_quant(&path, &[crate::quant::ggml::TYPE_F32])
        .err()
        .expect("raw interleaved rows must be refused")
        .to_string();
    assert!(
        err.contains("_proj.weight") && err.contains("quantis"),
        "{err}"
    );
}

#[test]
fn rows_that_do_not_divide_into_rotary_pairs_are_refused() {
    let mut model = ConvertedModel::metadata_only("llama", KV_HEADS);
    model
        .matrix("token_embd.weight", HIDDEN, &[0.5; VOCAB])
        .matrix("blk.0.attn_q.weight", HIDDEN, &[0.0; HEADS * HEAD_DIM + 1]);
    let refusal = model.refusal();
    assert!(refusal.contains("25 rows"), "{refusal}");
}

/// Biases are permuted with their weights, whether or not the architecture has
/// a key for them.
#[test]
fn an_interleaved_bias_follows_its_weight() {
    let mut model = numbered_qk("llama", KV_HEADS, true);
    model.vector("blk.0.attn_k.bias", &interleaved_rows(KV_HEADS));
    let weights = model.load().unwrap();
    assert_eq!(
        weights.vectors["layers.0.self_attn.k_proj.bias"],
        in_order(KV_HEADS * HEAD_DIM)
    );
}

/// The per-tensor entry point other readers use, on its own.
#[test]
fn one_tensor_can_be_restored_without_the_loader() {
    let arch = crate::detect_from_json(&serde_json::json!({
        "model_type": "llama", "hidden_size": HIDDEN, "num_hidden_layers": 1,
        "num_attention_heads": HEADS, "num_key_value_heads": KV_HEADS, "head_dim": HEAD_DIM,
    }));
    let restore = |key: &str, shape: &[usize], values: &mut [f32]| {
        restore_checkpoint_values(key, shape, values, "llama", &*arch)
    };
    let rows = KV_HEADS * HEAD_DIM;
    // Two distinct columns, so a row moved by the wrong stride shows.
    let pair = |row: f32| [row, row + 100.0];
    let mut values: Vec<f32> = interleaved_rows(KV_HEADS)
        .into_iter()
        .flat_map(pair)
        .collect();
    let expected: Vec<f32> = in_order(rows).into_iter().flat_map(pair).collect();
    restore("layers.0.self_attn.k_proj.weight", &[rows, 2], &mut values).unwrap();
    assert_eq!(values, expected);

    // V is not rewritten, nor is anything outside a layer.
    for key in ["layers.0.self_attn.v_proj.weight", "embed_tokens.weight"] {
        restore(key, &[rows, 2], &mut values).unwrap();
        assert_eq!(values, expected, "{key}");
    }
    let err = restore("layers.0.self_attn.k_proj.weight", &[rows, 3], &mut values).unwrap_err();
    assert!(err.to_string().contains("does not describe"), "{err}");
}
