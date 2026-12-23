use super::super::names::normalize_gguf_key;
use super::super::types::{GgufValue, ShardInfo};
use super::*;

//
// Exercise the `--keep-quant` path (`load_gguf_keep_quant` /
// `GgufFile::load_tensors_filtered_keep_quant`) that preserves the
// raw pre-dequant I2_S BitLinear bytes plus the trailing per-tensor
// scale f32 (microsoft/BitNet layout — see `dequantize_i2_s`).

fn kq_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}
fn kq_meta_str(buf: &mut Vec<u8>, key: &str, val: &str) {
    kq_str(buf, key);
    buf.extend_from_slice(&8u32.to_le_bytes()); // GGUF string type
    kq_str(buf, val);
}
fn kq_meta_u32(buf: &mut Vec<u8>, key: &str, val: u32) {
    kq_str(buf, key);
    buf.extend_from_slice(&4u32.to_le_bytes()); // GGUF uint32 type
    buf.extend_from_slice(&val.to_le_bytes());
}
fn kq_meta_f32(buf: &mut Vec<u8>, key: &str, val: f32) {
    kq_str(buf, key);
    buf.extend_from_slice(&6u32.to_le_bytes()); // GGUF float32 type
    buf.extend_from_slice(&val.to_le_bytes());
}
fn kq_tensor_info(buf: &mut Vec<u8>, name: &str, dims: &[u64], ty: u32, offset: u64) {
    kq_str(buf, name);
    buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
    for &d in dims {
        buf.extend_from_slice(&d.to_le_bytes());
    }
    buf.extend_from_slice(&ty.to_le_bytes());
    buf.extend_from_slice(&offset.to_le_bytes());
}

/// 32 bytes of I2_S packed trits — one full 128-element block.
const KQ_I2S_PACKED: [u8; 32] = [
    0b00_01_10_00,
    0x55,
    0xAA,
    0x0F,
    0xF0,
    0x33,
    0xCC,
    0x12,
    0x00,
    0x55,
    0xAA,
    0x0F,
    0xF0,
    0x33,
    0xCC,
    0x12,
    0x00,
    0x55,
    0xAA,
    0x0F,
    0xF0,
    0x33,
    0xCC,
    0x12,
    0x00,
    0x55,
    0xAA,
    0x0F,
    0xF0,
    0x33,
    0xCC,
    0x12,
];

/// Build a complete minimal llama GGUF: token_embd / output /
/// output_norm (F32) plus one I2_S "BitLinear" tensor
/// `blk.0.ffn_down.weight` (128 trits → 32 packed bytes). Its
/// shape matches neither orientation of the config's FFN, so the
/// orientation passes leave it untouched. When `scale` is `Some`,
/// the per-tensor scale f32 is appended immediately after the
/// packed trits (where `load_tensors_filtered_keep_quant` looks
/// for it).
fn build_i2s_gguf(scale: Option<f32>) -> Vec<u8> {
    build_i2s_gguf_opts(scale, true, true)
}

/// As [`build_i2s_gguf`] but lets a test omit `token_embd` (to drive the
/// missing-embed error) or `output` (to drive the tied-lm_head fallback).
fn build_i2s_gguf_opts(scale: Option<f32>, include_embed: bool, include_output: bool) -> Vec<u8> {
    const HIDDEN: u64 = 4;
    const VOCAB: u64 = 8;
    let f32t = crate::quant::ggml::TYPE_F32;
    let i2st = crate::quant::ggml::TYPE_I2_S;
    let align32 = |n: u64| n.div_ceil(32) * 32;

    // (name, dims, ggml_type, data) — the I2_S tensor's trailing scale
    // is part of its `data` here (it lives in the alignment slack after
    // the 32 declared bytes; the I2_S tensor is always last).
    let embed = vec![0u8; (HIDDEN * VOCAB * 4) as usize];
    let norm = vec![0u8; (HIDDEN * 4) as usize];
    let mut i2s = KQ_I2S_PACKED.to_vec();
    if let Some(s) = scale {
        i2s.extend_from_slice(&s.to_le_bytes());
    }
    let mut tensors: Vec<(&str, Vec<u64>, u32, Vec<u8>)> = Vec::new();
    if include_embed {
        tensors.push((
            "token_embd.weight",
            vec![HIDDEN, VOCAB],
            f32t,
            embed.clone(),
        ));
    }
    if include_output {
        tensors.push(("output.weight", vec![HIDDEN, VOCAB], f32t, embed));
    }
    tensors.push(("output_norm.weight", vec![HIDDEN], f32t, norm));
    tensors.push(("blk.0.ffn_down.weight", vec![32, 4], i2st, i2s));

    // Lay out 32-aligned data-section-relative offsets.
    let mut offsets = Vec::with_capacity(tensors.len());
    let mut running = 0u64;
    for (_, _, _, data) in &tensors {
        offsets.push(running);
        running = align32(running + data.len() as u64);
    }

    let mut buf = Vec::new();
    buf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
    buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&8u64.to_le_bytes()); // n_metadata
    kq_meta_str(&mut buf, "general.architecture", "llama");
    kq_meta_u32(&mut buf, "llama.embedding_length", HIDDEN as u32);
    kq_meta_u32(&mut buf, "llama.block_count", 1);
    kq_meta_u32(&mut buf, "llama.feed_forward_length", 16);
    kq_meta_u32(&mut buf, "llama.attention.head_count", 2);
    kq_meta_u32(&mut buf, "llama.attention.head_count_kv", 2);
    kq_meta_u32(&mut buf, "llama.attention.key_length", 2);
    kq_meta_f32(&mut buf, "llama.rope.freq_base", 10000.0);
    for ((name, dims, ty, _), &off) in tensors.iter().zip(&offsets) {
        kq_tensor_info(&mut buf, name, dims, *ty, off);
    }
    // Pad to the 32-byte data-section boundary, then write each tensor
    // at its declared offset.
    let pad = (32 - (buf.len() % 32)) % 32;
    buf.resize(buf.len() + pad, 0);
    let data_start = buf.len();
    for ((_, _, _, data), &off) in tensors.iter().zip(&offsets) {
        buf.resize(data_start + off as usize, 0);
        buf.extend_from_slice(data);
    }
    buf
}

fn write_tmp_gguf(bytes: &[u8]) -> (tempfile::TempDir, std::path::PathBuf) {
    use std::io::Write;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("bitnet.gguf");
    std::fs::File::create(&path)
        .unwrap()
        .write_all(bytes)
        .unwrap();
    (dir, path)
}

/// A one-layer model as llama.cpp's converter would write it, small enough to
/// state every value. The dimensions are chosen to tell mistakes apart: unequal
/// Q and KV head counts, and three rotary pairs per head so that interleaving
/// is not its own inverse.
///
/// Norms a test does not write are written as ones, so that only the tensor
/// under test can be what a load objects to.
struct ConvertedModel {
    architecture: &'static str,
    metadata: Vec<(String, GgufValue)>,
    tensors: Vec<(String, Vec<usize>, Vec<f32>)>,
    /// A norm to leave out instead.
    omitted: Option<&'static str>,
}

const HIDDEN: usize = 24;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 6;
const FFN: usize = 40;
const VOCAB: usize = 32;

impl ConvertedModel {
    fn new(architecture: &'static str) -> Self {
        Self::with_kv_heads(architecture, KV_HEADS)
    }

    fn with_kv_heads(architecture: &'static str, kv_heads: usize) -> Self {
        let mut model = Self::metadata_only(architecture, kv_heads);
        let constant = |rows: usize| vec![0.5; rows];
        model
            .matrix("token_embd.weight", HIDDEN, &constant(VOCAB))
            .matrix("blk.0.attn_q.weight", HIDDEN, &constant(HEADS * HEAD_DIM))
            .matrix(
                "blk.0.attn_k.weight",
                HIDDEN,
                &constant(kv_heads * HEAD_DIM),
            )
            .matrix(
                "blk.0.attn_v.weight",
                HIDDEN,
                &constant(kv_heads * HEAD_DIM),
            )
            .matrix(
                "blk.0.attn_output.weight",
                HEADS * HEAD_DIM,
                &constant(HIDDEN),
            )
            .matrix("blk.0.ffn_gate.weight", HIDDEN, &constant(FFN))
            .matrix("blk.0.ffn_up.weight", HIDDEN, &constant(FFN))
            .matrix("blk.0.ffn_down.weight", FFN, &constant(HIDDEN));
        model
    }

    fn metadata_only(architecture: &'static str, kv_heads: usize) -> Self {
        let mut model = Self {
            architecture,
            metadata: vec![(
                GGUF_GENERAL_ARCHITECTURE.to_string(),
                GgufValue::String(architecture.to_string()),
            )],
            tensors: Vec::new(),
            omitted: None,
        };
        for (key, value) in [
            (GGUF_EMBEDDING_LENGTH, HIDDEN),
            (GGUF_BLOCK_COUNT, 1),
            (GGUF_FEED_FORWARD_LENGTH, FFN),
            (GGUF_ATTENTION_HEAD_COUNT, HEADS),
            (GGUF_ATTENTION_HEAD_COUNT_KV, kv_heads),
            (GGUF_ATTENTION_KEY_LENGTH, HEAD_DIM),
            (GGUF_VOCAB_SIZE, VOCAB),
        ] {
            model.meta(key, GgufValue::U32(value as u32));
        }
        model.meta(GGUF_ROPE_FREQ_BASE, GgufValue::F32(10_000.0));
        model
    }

    /// Architecture-scoped metadata.
    fn meta(&mut self, key: &str, value: GgufValue) -> &mut Self {
        self.metadata
            .push((format!("{}.{key}", self.architecture), value));
        self
    }

    fn raw_tensor(&mut self, name: &str, dims: &[usize], values: &[f32]) -> &mut Self {
        self.tensors
            .push((name.to_string(), dims.to_vec(), values.to_vec()));
        self
    }

    fn vector(&mut self, name: &str, values: &[f32]) -> &mut Self {
        self.raw_tensor(name, &[values.len()], values)
    }

    /// A matrix whose every row holds one repeated value.
    fn matrix(&mut self, name: &str, columns: usize, rows: &[f32]) -> &mut Self {
        let values: Vec<f32> = rows
            .iter()
            .flat_map(|&row| std::iter::repeat_n(row, columns))
            .collect();
        self.raw_tensor(name, &[columns, rows.len()], &values)
    }

    fn norm_names(&self) -> &'static [&'static str] {
        match self.architecture {
            "gemma2" | "gemma3" => &[
                "output_norm.weight",
                "blk.0.attn_norm.weight",
                "blk.0.post_attention_norm.weight",
                "blk.0.ffn_norm.weight",
                "blk.0.post_ffw_norm.weight",
            ],
            "olmo2" | "exaone4" => &[
                "output_norm.weight",
                "blk.0.post_attention_norm.weight",
                "blk.0.post_ffw_norm.weight",
            ],
            _ => &[
                "output_norm.weight",
                "blk.0.attn_norm.weight",
                "blk.0.ffn_norm.weight",
            ],
        }
    }

    fn save(&self) -> (tempfile::TempDir, std::path::PathBuf) {
        let mut writer = crate::loading::gguf::GgufWriter::new();
        for (key, value) in &self.metadata {
            writer.meta(key, value.clone());
        }
        let mut tensors = self.tensors.clone();
        for name in self.norm_names() {
            let written = tensors.iter().any(|(written, ..)| written == name);
            if !written && self.omitted != Some(*name) {
                tensors.push((name.to_string(), vec![HIDDEN], vec![1.0; HIDDEN]));
            }
        }
        for (name, dims, values) in tensors {
            writer.tensor(crate::loading::gguf::GgufTensor {
                name,
                dims: dims.iter().map(|&d| d as u64).collect(),
                ggml_type: crate::quant::ggml::TYPE_F32,
                data: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            });
        }
        write_tmp_gguf(&writer.to_bytes())
    }

    fn load(&self) -> Result<ModelWeights, ModelError> {
        let (_dir, path) = self.save();
        load_gguf(&path)
    }

    fn refusal(&self) -> String {
        match self.load() {
            Ok(_) => panic!("the loader accepted a file it should refuse"),
            Err(e) => e.to_string(),
        }
    }

    fn config(&self) -> serde_json::Value {
        let (_dir, path) = self.save();
        GgufFile::open(&path).unwrap().to_config_json()
    }
}

// Dequant tests are in format::quant::ggml::tests

mod key_normalisation_and_config;
mod metadata_facts;
mod mla_fields_and_tensor_loading;
mod name_coverage;
mod value_translation;
