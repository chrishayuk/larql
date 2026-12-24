//! Architecture-detection tests, split by concern.
//!
//! Kept under `detect/tests/` rather than alongside implementation files so
//! the suite can exercise `detect`-private items (`config_io`) through the
//! module tree.

mod bloom_semantics;
mod declared_scalars;
mod disk_path;
mod families_dense;
mod families_moe;
mod family_config_defaults;
mod gemma1_semantics;
mod gemma4;
mod gpt2_aliases;
mod gpt2_semantics;
mod gpt_neo_semantics;
mod gpt_neox_semantics;
mod gptj_semantics;
mod kv_recompute;
mod norm_eps;
mod olmo2_identity;
mod openai_gpt_semantics;
mod opt_semantics;
mod qwen35_hybrid;
mod qwen_moe_shared_expert;
mod qwen_qkv_bias;
mod real_configs;
mod rope_scaling;
mod routing;
mod support;
