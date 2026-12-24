//! Model architecture implementations.
//!
//! Each file corresponds to a HuggingFace `model_type` value.
//! Every architecture implements [`ModelArchitecture`](crate::config::ModelArchitecture)
//! and returns its own `model_type` from `family()`.

pub mod bitnet;
pub mod bloom;
pub mod deepseek;
pub mod deepseek_v4;
pub mod exaone4;
pub mod gemma1;
pub mod gemma2;
pub mod gemma3;
pub mod gemma4;
pub(crate) mod gemma_gguf;
pub mod generic;
pub mod glm5;
pub mod glm5_next;
pub mod gpt2;
pub mod gpt_neo;
pub mod gpt_neox;
pub mod gpt_oss;
pub mod gptj;
pub mod granite;
pub mod kimi;
pub mod kimi_k3;
pub mod lfm2;
pub mod llama;
pub mod mamba2;
pub mod mistral;
pub mod mixtral;
pub mod moss_tts_realtime;
pub mod muse_glimmer;
pub mod olmo2;
pub mod olmoe;
pub mod openai_gpt;
pub mod opt;
pub mod qwen;
pub mod starcoder2;
pub mod tinymodel;
