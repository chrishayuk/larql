//! GGUF format constants — magic number, type IDs, key names, replacement table.

pub(crate) const GGUF_MAGIC: u32 = 0x46554747; // "GGUF" little-endian

// Metadata value types
pub(crate) const GGUF_TYPE_UINT8: u32 = 0;
pub(crate) const GGUF_TYPE_INT8: u32 = 1;
pub(crate) const GGUF_TYPE_UINT16: u32 = 2;
pub(crate) const GGUF_TYPE_INT16: u32 = 3;
pub(crate) const GGUF_TYPE_UINT32: u32 = 4;
pub(crate) const GGUF_TYPE_INT32: u32 = 5;
pub(crate) const GGUF_TYPE_FLOAT32: u32 = 6;
pub(crate) const GGUF_TYPE_BOOL: u32 = 7;
pub(crate) const GGUF_TYPE_STRING: u32 = 8;
pub(crate) const GGUF_TYPE_ARRAY: u32 = 9;
pub(crate) const GGUF_TYPE_UINT64: u32 = 10;
pub(crate) const GGUF_TYPE_INT64: u32 = 11;
pub(crate) const GGUF_TYPE_FLOAT64: u32 = 12;

pub(crate) const GGUF_GENERAL_ARCHITECTURE: &str = "general.architecture";
/// Data-section alignment key, and the value GGUF specifies when it is absent.
pub(crate) const GGUF_GENERAL_ALIGNMENT: &str = "general.alignment";
pub(crate) const GGUF_DEFAULT_ALIGNMENT: u64 = 32;
pub(crate) const GGUF_EMBEDDING_LENGTH: &str = "embedding_length";
pub(crate) const GGUF_BLOCK_COUNT: &str = "block_count";
pub(crate) const GGUF_FEED_FORWARD_LENGTH: &str = "feed_forward_length";
// MoE-only architectures (DeepSeek-V4 family) omit the global
// `feed_forward_length` and emit only the per-expert size — fall back
// to it so config validation doesn't reject the model with
// `intermediate_size: must be greater than 0`.
pub(crate) const GGUF_EXPERT_FEED_FORWARD_LENGTH: &str = "expert_feed_forward_length";
pub(crate) const GGUF_ATTENTION_HEAD_COUNT: &str = "attention.head_count";
pub(crate) const GGUF_ATTENTION_HEAD_COUNT_KV: &str = "attention.head_count_kv";
pub(crate) const GGUF_ATTENTION_KEY_LENGTH: &str = "attention.key_length";
pub(crate) const GGUF_ROPE_FREQ_BASE: &str = "rope.freq_base";
// MLA-specific metadata keys emitted by llama.cpp for DeepSeek-V2/V3/Kimi-K2
// family models. `_mla` variants carry the pre-absorption per-head dims;
// non-`_mla` variants carry the (possibly larger) absorbed/effective sizes.
// `rope.dimension_count` is the RoPE-positional portion of each Q/K head
// (qk_rope_head_dim in the HF config).
pub(crate) const GGUF_ATTENTION_KEY_LENGTH_MLA: &str = "attention.key_length_mla";
pub(crate) const GGUF_ATTENTION_VALUE_LENGTH: &str = "attention.value_length";
pub(crate) const GGUF_ATTENTION_VALUE_LENGTH_MLA: &str = "attention.value_length_mla";
pub(crate) const GGUF_ATTENTION_Q_LORA_RANK: &str = "attention.q_lora_rank";
pub(crate) const GGUF_ATTENTION_KV_LORA_RANK: &str = "attention.kv_lora_rank";
pub(crate) const GGUF_ROPE_DIMENSION_COUNT: &str = "rope.dimension_count";
pub(crate) const GGUF_VOCAB_SIZE: &str = "vocab_size";
pub(crate) const GGUF_CONTEXT_LENGTH: &str = "context_length";
pub(crate) const GGUF_SLIDING_WINDOW_PATTERN: &str = "attention.sliding_window_pattern";
pub(crate) const GGUF_LAYER_NORM_RMS_EPS: &str = "attention.layer_norm_rms_epsilon";
pub(crate) const GGUF_LAYER_NORM_EPS: &str = "attention.layer_norm_epsilon";

// RoPE scaling. `rope.scale_linear` is the pre-2024 spelling of the factor.
pub(crate) const GGUF_ROPE_SCALING_TYPE: &str = "rope.scaling.type";
pub(crate) const GGUF_ROPE_SCALING_FACTOR: &str = "rope.scaling.factor";
pub(crate) const GGUF_ROPE_SCALE_LINEAR: &str = "rope.scale_linear";
pub(crate) const GGUF_ROPE_SCALING_ATTN_FACTOR: &str = "rope.scaling.attn_factor";
pub(crate) const GGUF_ROPE_SCALING_ORIGINAL_CONTEXT: &str = "rope.scaling.original_context_length";
pub(crate) const GGUF_ROPE_YARN_LOG_MULTIPLIER: &str = "rope.scaling.yarn_log_multiplier";
pub(crate) const GGUF_ROPE_YARN_EXT_FACTOR: &str = "rope.scaling.yarn_ext_factor";
pub(crate) const GGUF_ROPE_YARN_ATTN_FACTOR: &str = "rope.scaling.yarn_attn_factor";
pub(crate) const GGUF_ROPE_YARN_BETA_FAST: &str = "rope.scaling.yarn_beta_fast";
pub(crate) const GGUF_ROPE_YARN_BETA_SLOW: &str = "rope.scaling.yarn_beta_slow";
/// Per-pair rotary frequency divisors, for scalings the metadata cannot state.
pub(crate) const GGUF_ROPE_FREQS_TENSOR: &str = "rope_freqs.weight";

/// Counts and widths that mean the same thing in GGUF and in `config.json`,
/// as `(gguf suffix, hf key)`. Zero is GGUF's "none", so it is not copied.
pub(crate) const GGUF_TO_HF_COUNTS: &[(&str, &str)] = &[
    ("attention.sliding_window", "sliding_window"),
    ("expert_count", "num_local_experts"),
    ("expert_used_count", "num_experts_per_tok"),
    ("expert_shared_count", "n_shared_experts"),
    (GGUF_EXPERT_FEED_FORWARD_LENGTH, "moe_intermediate_size"),
    ("leading_dense_block_count", "first_k_dense_replace"),
];
/// As [`GGUF_TO_HF_COUNTS`], for floats.
pub(crate) const GGUF_TO_HF_FLOATS: &[(&str, &str)] = &[
    ("attn_logit_softcapping", "attn_logit_softcapping"),
    ("final_logit_softcapping", "final_logit_softcapping"),
    // The sliding-layer rotary base, where it differs from `rope.freq_base`.
    ("rope.freq_base_swa", "rope_local_base_freq"),
    ("expert_weights_scale", "routed_scaling_factor"),
];

pub(crate) const HF_MODEL_TYPE: &str = "model_type";
pub(crate) const HF_HIDDEN_SIZE: &str = "hidden_size";
pub(crate) const HF_NUM_HIDDEN_LAYERS: &str = "num_hidden_layers";
pub(crate) const HF_INTERMEDIATE_SIZE: &str = "intermediate_size";
pub(crate) const HF_NUM_ATTENTION_HEADS: &str = "num_attention_heads";
pub(crate) const HF_NUM_KEY_VALUE_HEADS: &str = "num_key_value_heads";
pub(crate) const HF_HEAD_DIM: &str = "head_dim";
pub(crate) const HF_ROPE_THETA: &str = "rope_theta";
pub(crate) const HF_VOCAB_SIZE: &str = "vocab_size";
pub(crate) const HF_ROPE_SCALING: &str = "rope_scaling";
pub(crate) const HF_PARTIAL_ROTARY_FACTOR: &str = "partial_rotary_factor";
pub(crate) const HF_LAYER_TYPES: &str = "layer_types";
pub(crate) const HF_SLIDING_WINDOW_PATTERN: &str = "sliding_window_pattern";

pub(crate) const TOKENIZER_JSON: &str = "tokenizer.json";
pub(crate) const TOKENIZER_MODEL: &str = "model";
pub(crate) const TOKENIZER_VOCAB: &str = "vocab";

pub(crate) const GGUF_OUTPUT_WEIGHT: &str = "output.weight";

pub(crate) const GGUF_TO_HF_KEY_REPLACEMENTS: &[(&str, &str)] = &[
    ("blk.", "layers."),
    ("attn_qkv.", "self_attn.qkv_proj."),
    ("attn_q.", "self_attn.q_proj."),
    ("attn_k.", "self_attn.k_proj."),
    ("attn_v.", "self_attn.v_proj."),
    ("attn_output.", "self_attn.o_proj."),
    ("attn_q_norm.", "self_attn.q_norm."),
    ("attn_k_norm.", "self_attn.k_norm."),
    ("ffn_gate.", "mlp.gate_proj."),
    ("ffn_up.", "mlp.up_proj."),
    ("ffn_down.", "mlp.down_proj."),
    ("attn_norm.", "input_layernorm."),
    ("ffn_norm.", "post_attention_layernorm."),
    ("token_embd.", "embed_tokens."),
    ("position_embd.", "wpe."),
    ("output_norm.", "norm."),
    ("output.", "lm_head."),
];

// Tensor type constants moved to format::quant::ggml
