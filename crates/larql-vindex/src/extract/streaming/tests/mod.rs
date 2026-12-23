//! The streaming extraction as a whole, over checkpoints written both ways: as
//! safetensors, and as the GGUF llama.cpp's converter would make of them.

mod fixture;
mod gguf_matches_safetensors;
mod gguf_source;
