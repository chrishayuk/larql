//! Facts GGUF states in metadata reach the model config, and a rotary scaling
//! this build cannot run is refused.

use super::*;

fn strings(value: &str) -> GgufValue {
    GgufValue::String(value.to_string())
}

#[test]
fn window_softcaps_and_expert_counts_reach_the_config() {
    let mut model = ConvertedModel::new("gemma2");
    model
        .meta("attention.sliding_window", GgufValue::U32(4096))
        .meta("attn_logit_softcapping", GgufValue::F32(50.0))
        .meta("final_logit_softcapping", GgufValue::F32(30.0))
        .meta("expert_count", GgufValue::U32(8))
        .meta("expert_used_count", GgufValue::U32(2))
        .meta("expert_shared_count", GgufValue::U32(0));
    let config = model.config();
    assert_eq!(config["sliding_window"], 4096);
    assert_eq!(config["attn_logit_softcapping"], 50.0);
    assert_eq!(config["final_logit_softcapping"], 30.0);
    assert_eq!(config["num_local_experts"], 8);
    assert_eq!(config["num_experts_per_tok"], 2);
    // Zero is GGUF's "none".
    assert!(config.get("n_shared_experts").is_none());

    let weights = model.load().unwrap();
    assert_eq!(weights.arch.attn_logit_softcapping(), Some(50.0));
    assert_eq!(weights.arch.final_logit_softcapping(), Some(30.0));
}

#[test]
fn a_sliding_schedule_is_read_as_flags_or_as_a_period() {
    let flags = GgufValue::Array([true, false].map(GgufValue::Bool).to_vec());
    let mut model = ConvertedModel::new("llama");
    model.meta(GGUF_SLIDING_WINDOW_PATTERN, flags);
    assert_eq!(
        model.config()["layer_types"],
        serde_json::json!(["sliding_attention", "full_attention"])
    );

    let mut model = ConvertedModel::new("llama");
    model.meta(GGUF_SLIDING_WINDOW_PATTERN, GgufValue::U32(6));
    assert_eq!(model.config()["sliding_window_pattern"], 6);
}

#[test]
fn a_layer_norm_epsilon_is_read_when_there_is_no_rms_one() {
    let mut model = ConvertedModel::new("gpt2");
    model.meta(GGUF_LAYER_NORM_EPS, GgufValue::F32(0.5));
    assert_eq!(model.config()["layer_norm_epsilon"], 0.5);
}

#[test]
fn granite_multipliers_reach_the_architecture() {
    let mut model = ConvertedModel::new("granite");
    model
        .meta("embedding_scale", GgufValue::F32(12.0))
        .meta("residual_scale", GgufValue::F32(0.25))
        .meta("attention.scale", GgufValue::F32(0.5))
        .meta("logit_scale", GgufValue::F32(8.0));
    let weights = model.load().unwrap();
    assert_eq!(weights.arch.embed_scale(), Some(12.0));
    assert_eq!(weights.arch.residual_multiplier(), 0.25);
    assert_eq!(weights.arch.attention_multiplier(), 0.5);
    assert_eq!(weights.arch.logits_scaling(), 8.0);
}

#[test]
fn linear_scaling_is_read_with_or_without_its_type() {
    let factor = || GgufValue::F32(4.0);
    let mut typed = ConvertedModel::new("llama");
    typed
        .meta(GGUF_ROPE_SCALING_TYPE, strings("linear"))
        .meta(GGUF_ROPE_SCALING_FACTOR, factor());
    let mut untyped = ConvertedModel::new("llama");
    untyped.meta(GGUF_ROPE_SCALE_LINEAR, factor());
    for model in [typed, untyped] {
        let weights = model.load().unwrap();
        let scaling = weights.arch.config().rope_scaling.as_ref().unwrap();
        assert_eq!(
            (scaling.scaling_type.as_str(), scaling.factor),
            ("linear", 4.0)
        );
    }
}

#[test]
fn no_scaling_is_not_a_scaling() {
    let mut none = ConvertedModel::new("llama");
    none.meta(GGUF_ROPE_SCALING_TYPE, strings("none"))
        .meta(GGUF_ROPE_SCALING_FACTOR, GgufValue::F32(4.0));
    let mut unit = ConvertedModel::new("llama");
    unit.meta(GGUF_ROPE_SCALING_FACTOR, GgufValue::F32(1.0));
    let mut table = ConvertedModel::new("llama");
    table.vector(GGUF_ROPE_FREQS_TENSOR, &[1.0; 3]);
    for model in [none, unit, table] {
        assert!(model.load().unwrap().arch.config().rope_scaling.is_none());
    }
}

fn yarn(extra: &[(&str, f32)]) -> ConvertedModel {
    let mut model = ConvertedModel::new("qwen2");
    model
        .meta(GGUF_ROPE_SCALING_TYPE, strings("yarn"))
        .meta(GGUF_ROPE_SCALING_FACTOR, GgufValue::F32(4.0));
    for (key, value) in extra {
        model.meta(key, GgufValue::F32(*value));
    }
    model
}

#[test]
fn yarn_scaling_carries_its_parameters() {
    let mut model = yarn(&[
        (GGUF_ROPE_YARN_BETA_FAST, 16.0),
        (GGUF_ROPE_YARN_BETA_SLOW, 2.0),
        // The amplitude YaRN derives from a factor of four.
        (GGUF_ROPE_YARN_ATTN_FACTOR, 1.138_629_4),
    ]);
    model.meta(GGUF_ROPE_SCALING_ORIGINAL_CONTEXT, GgufValue::U32(32768));
    assert_eq!(
        model.config()["rope_scaling"],
        serde_json::json!({
            "rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768,
            "beta_fast": 16.0, "beta_slow": 2.0,
        })
    );
    model.load().unwrap();

    let mut from_context = yarn(&[]);
    from_context.meta(GGUF_CONTEXT_LENGTH, GgufValue::U32(2048));
    assert_eq!(
        from_context.config()["rope_scaling"]["original_max_position_embeddings"],
        2048
    );
}

/// Without a stretch YaRN leaves the amplitude at one, so one is what a stated
/// attention factor must agree with.
#[test]
fn a_yarn_factor_of_one_implies_a_unit_amplitude() {
    for (stated, accepted) in [(1.0, true), (1.2, false)] {
        let mut model = ConvertedModel::new("qwen2");
        model
            .meta(GGUF_ROPE_SCALING_TYPE, strings("yarn"))
            .meta(GGUF_ROPE_SCALING_FACTOR, GgufValue::F32(1.0))
            .meta(GGUF_ROPE_YARN_ATTN_FACTOR, GgufValue::F32(stated))
            .meta(GGUF_CONTEXT_LENGTH, GgufValue::U32(2048));
        assert_eq!(model.load().is_ok(), accepted, "{stated}");
    }
}

#[test]
fn yarn_that_cannot_be_reproduced_is_refused() {
    assert!(yarn(&[]).refusal().contains(GGUF_CONTEXT_LENGTH));
    for key in [
        GGUF_ROPE_YARN_LOG_MULTIPLIER,
        GGUF_ROPE_SCALING_ATTN_FACTOR,
        GGUF_ROPE_YARN_EXT_FACTOR,
        GGUF_ROPE_YARN_ATTN_FACTOR,
    ] {
        let mut model = yarn(&[(key, 0.5)]);
        model.meta(GGUF_CONTEXT_LENGTH, GgufValue::U32(2048));
        let refusal = model.refusal();
        assert!(refusal.contains(key), "{key}: {refusal}");
    }
}

#[test]
fn an_unsupported_scaling_type_is_refused_by_name() {
    let mut model = ConvertedModel::new("phi3");
    model.meta(GGUF_ROPE_SCALING_TYPE, strings("longrope"));
    let refusal = model.refusal();
    assert!(refusal.contains("longrope"), "{refusal}");
    // The config carries it too, for callers that only build the config.
    assert_eq!(model.config()["rope_scaling"]["rope_type"], "longrope");
}

/// Divisors Llama 3's published bands (factor 8, wavelengths 2048 to 8192)
/// give eight rotary pairs at theta 500000, computed outside this crate.
const LLAMA3_DIVISORS: [f32; 8] = [1.0, 1.0, 1.0, 1.0, 2.694_529_7, 8.0, 8.0, 8.0];

fn with_rope_freqs(divisors: &[f32]) -> ConvertedModel {
    let mut model = ConvertedModel::new("llama");
    model
        .meta(GGUF_ROPE_FREQ_BASE, GgufValue::F32(500_000.0))
        .vector(GGUF_ROPE_FREQS_TENSOR, divisors);
    model
}

/// Llama 3.1 GGUFs state their scaling only as this tensor.
#[test]
fn a_llama3_frequency_table_becomes_llama3_scaling() {
    let weights = with_rope_freqs(&LLAMA3_DIVISORS).load().unwrap();
    let scaling = weights.arch.config().rope_scaling.as_ref().unwrap();
    assert_eq!(
        (scaling.scaling_type.as_str(), scaling.factor),
        ("llama3", 8.0)
    );
    assert!(!weights.vectors.contains_key(GGUF_ROPE_FREQS_TENSOR));
}

#[test]
fn an_unrecognised_frequency_table_is_refused() {
    let mut divisors = LLAMA3_DIVISORS;
    divisors[4] = 3.0;
    let refusal = with_rope_freqs(&divisors).refusal();
    assert!(refusal.contains(GGUF_ROPE_FREQS_TENSOR), "{refusal}");
}

/// Gemma 4 leaves the pairs past its rotary fraction unrotated, and writes the
/// table beside a config that already says so.
#[test]
fn a_partial_rotary_table_must_match_the_declared_fraction() {
    let table = [1.0, 1e30, 1e30, 1e30];
    let mut declared = serde_json::json!({ "partial_rotary_factor": 0.25 });
    apply_rope_freqs(&table, &mut declared).unwrap();
    assert!(declared.get("rope_scaling").is_none());
    apply_rope_freqs(&table, &mut serde_json::json!({})).unwrap_err();
}
