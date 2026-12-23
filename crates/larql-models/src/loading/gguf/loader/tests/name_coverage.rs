//! Every tensor in the file reaches the model, or the load is refused.

use super::*;

#[test]
fn qwen3_qk_norms_reach_the_keys_the_architecture_reads() {
    let mut model = ConvertedModel::new("qwen3");
    model
        .vector("blk.0.attn_q_norm.weight", &[2.0; HEAD_DIM])
        .vector("blk.0.attn_k_norm.weight", &[3.0; HEAD_DIM]);
    let weights = model.load().unwrap();
    let key = |key: Option<String>| key.expect("qwen3 has QK norms");
    assert_eq!(
        weights.vectors[&key(weights.arch.attn_q_norm_key(0))],
        [2.0; HEAD_DIM]
    );
    assert_eq!(
        weights.vectors[&key(weights.arch.attn_k_norm_key(0))],
        [3.0; HEAD_DIM]
    );
}

/// OLMo-2 and EXAONE-4 normalise after each sublayer and have no input norm.
#[test]
fn post_norm_families_load_both_block_norms() {
    for architecture in ["olmo2", "exaone4"] {
        let mut model = ConvertedModel::new(architecture);
        model
            .vector("blk.0.post_attention_norm.weight", &[2.0; HIDDEN])
            .vector("blk.0.post_ffw_norm.weight", &[3.0; HIDDEN])
            .vector("blk.0.attn_q_norm.weight", &[4.0; HEAD_DIM])
            .vector("blk.0.attn_k_norm.weight", &[5.0; HEAD_DIM]);
        let weights = model.load().unwrap();
        let arch = &*weights.arch;
        assert_eq!(
            weights.vectors[&arch.post_attention_layernorm_key(0)],
            [2.0; HIDDEN],
            "{architecture}"
        );
        let post_ffn = arch.post_feedforward_layernorm_key(0).unwrap();
        assert_eq!(weights.vectors[&post_ffn], [3.0; HIDDEN], "{architecture}");
    }
}

/// BitNet names its sub-norms the way GGUF does.
#[test]
fn a_norm_only_the_architecture_knows_is_loaded() {
    let mut model = ConvertedModel::new("bitnet");
    model.vector("blk.0.attn_sub_norm.weight", &[2.0; HIDDEN]);
    let weights = model.load().unwrap();
    let key = &weights.arch.sub_norm_keys(0)[0];
    assert_eq!(weights.vectors[key], [2.0; HIDDEN]);
}

#[test]
fn an_unknown_tensor_is_refused_by_name() {
    let mut model = ConvertedModel::new("llama");
    model.vector("blk.0.mystery_output.weight", &[1.0; HIDDEN]);
    let refusal = model.refusal();
    assert!(refusal.contains("blk.0.mystery_output.weight"), "{refusal}");
    assert!(refusal.contains("safetensors"), "{refusal}");
}

#[test]
fn a_long_list_of_unknown_tensors_is_summarised() {
    let mut model = ConvertedModel::new("llama");
    for i in 0..7 {
        model.vector(&format!("mystery_{i}"), &[1.0]);
    }
    let refusal = model.refusal();
    assert!(
        refusal.contains("7 tensor(s)") && refusal.contains("and 2 more"),
        "{refusal}"
    );
}

/// The key exists in the shared table, but an architecture without QK norm
/// would load it and never read it.
#[test]
fn a_qk_norm_the_architecture_does_not_read_is_refused() {
    for stem in ["attn_q_norm", "attn_k_norm"] {
        let name = format!("blk.0.{stem}.weight");
        let mut model = ConvertedModel::new("llama");
        model.vector(&name, &[1.0; HEAD_DIM]);
        let refusal = model.refusal();
        assert!(refusal.contains(&name), "{refusal}");
    }
}

#[test]
fn an_unknown_tensor_the_caller_skips_is_not_refused() {
    let mut model = ConvertedModel::new("llama");
    model.vector("mystery", &[1.0]);
    let (_dir, path) = model.save();
    load_gguf_filtered(&path, &|key| key == "mystery").unwrap();
}

#[test]
fn legacy_rotary_tables_are_ignored() {
    let mut model = ConvertedModel::new("llama");
    model.vector("blk.0.attn_rot_embd.weight", &[1.0; 3]);
    let weights = model.load().unwrap();
    assert!(!weights.vectors.keys().any(|k| k.contains("rot_embd")));
}

#[test]
fn a_stacked_expert_tensor_is_refused_by_name() {
    let mut model = ConvertedModel::new("llama");
    model.raw_tensor("blk.0.ffn_down.weight", &[2, 3, 2], &[1.0; 12]);
    let refusal = model.refusal();
    assert!(refusal.contains("blk.0.ffn_down.weight"), "{refusal}");
    assert!(refusal.contains("3 dimensions"), "{refusal}");
}

#[test]
fn an_absurd_layer_count_is_refused() {
    let mut model = ConvertedModel::new("llama");
    model.meta(GGUF_BLOCK_COUNT, GgufValue::U32(u32::MAX));
    let refusal = model.refusal();
    assert!(refusal.contains("4294967295 layers"), "{refusal}");
}

/// A tensor of the wrong rank is found from the header, without a load.
#[test]
fn unloadable_tensors_are_refused_from_the_header() {
    let mut model = ConvertedModel::new("llama");
    model.raw_tensor("blk.0.ffn_down_exps.weight", &[2, 3, 2], &[1.0; 12]);
    let (_dir, path) = model.save();
    let gguf = GgufFile::open(&path).unwrap();
    let arch = crate::detect_from_json(&gguf.checked_config_json().unwrap());
    let err = refuse_unloadable_tensors(&gguf, &|_| false, &*arch).unwrap_err();
    assert!(err.to_string().contains("3 dimensions"), "{err}");
    refuse_unloadable_tensors(&gguf, &|key| key.contains("exps"), &*arch).unwrap();
}

#[test]
fn a_missing_norm_is_refused_at_load() {
    let mut model = ConvertedModel::new("llama");
    model.omitted = Some("blk.0.attn_norm.weight");
    let refusal = model.refusal();
    assert!(refusal.contains("layers.0.input_layernorm"), "{refusal}");
    // Left out by the caller's own filter, it is not missing.
    let (_dir, path) = model.save();
    load_gguf_filtered(&path, &|key| key.contains("input_layernorm")).unwrap();
}
