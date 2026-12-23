//! A GPT-NeoX miniature in Hugging Face's own `GPTNeoXForCausalLM` layout:
//! `nn.Linear` projections (`[out, in]`), Q/K/V fused inside each head in
//! one `query_key_value`, rotary over a quarter of each head, both
//! branches read off the carrier entering the layer, an exact GELU, and an
//! untied head (`embed_out`).
//!
//! The head is wide enough that its rotated quarter holds two frequencies,
//! so a frequency computed over the wrong width shows.
//!
//! [`GptNeoxMiniature`] holds the stored tensors for an independent
//! forward.

use std::path::Path;

use super::fixtures::{lcg_values, norm_values, ShardBuilder};

pub const NEOX_HIDDEN: usize = 32;
pub const NEOX_LAYERS: usize = 2;
pub const NEOX_HEADS: usize = 2;
pub const NEOX_HEAD_DIM: usize = NEOX_HIDDEN / NEOX_HEADS;
pub const NEOX_INNER: usize = 4 * NEOX_HIDDEN;
pub const NEOX_VOCAB: usize = 32;
pub const NEOX_POSITIONS: usize = 32;
pub const NEOX_ROTARY_PCT: f64 = 0.25;
pub const NEOX_ROTARY_BASE: f64 = 10_000.0;
pub const NEOX_EPS: f64 = 1e-5;
pub const NEOX_TOKENS: [u32; 10] = [3, 17, 28, 0, 11, 5, 9, 2, 30, 7];
/// What `GPTNeoXAttention` registers as `masked_bias`.
const MASK_FILL: f32 = -1e9;
/// The seeded values sit in ±0.05: Q/K/V, and the MLP either side of its
/// activation, and the output head are scaled so that a mis-split head, a
/// wrong rotation or the other GELU shows in the logits.
const ATTENTION_SCALE: f32 = 8.0;
const MLP_SCALE: f32 = 20.0;
const HEAD_SCALE: f32 = 20.0;

/// One layer's stored tensors; every projection `[out, in]`.
pub struct GptNeoxLayer {
    pub input_norm_w: Vec<f32>,
    pub input_norm_b: Vec<f32>,
    /// `[3 * hidden, hidden]`: rows run `q0 k0 v0 q1 k1 v1`.
    pub qkv_w: Vec<f32>,
    pub qkv_b: Vec<f32>,
    pub dense_w: Vec<f32>,
    pub dense_b: Vec<f32>,
    pub post_norm_w: Vec<f32>,
    pub post_norm_b: Vec<f32>,
    pub up_w: Vec<f32>,
    pub up_b: Vec<f32>,
    pub down_w: Vec<f32>,
    pub down_b: Vec<f32>,
}

pub struct GptNeoxMiniature {
    pub embed_in: Vec<f32>,
    pub layers: Vec<GptNeoxLayer>,
    pub final_norm_w: Vec<f32>,
    pub final_norm_b: Vec<f32>,
    pub embed_out: Vec<f32>,
}

/// One miniature's deliberate variations from the plain model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GptNeoxForm {
    /// Declare `use_parallel_residual`; a silent config runs the class
    /// default, `true`.
    pub parallel: Option<bool>,
    /// Declare `rotary_pct`; a silent config runs the class default, 0.25.
    pub rotary_pct: Option<f64>,
    /// Ship the registered mask and rotary buffers.
    pub buffers: bool,
    /// The base the stored `inv_freq` was computed from.
    pub stored_base: f64,
    /// Ship `embed_out` (`false` leaves an untied model without a head).
    pub head: bool,
}

impl Default for GptNeoxForm {
    fn default() -> Self {
        Self {
            parallel: Some(true),
            rotary_pct: Some(NEOX_ROTARY_PCT),
            buffers: true,
            stored_base: NEOX_ROTARY_BASE,
            head: true,
        }
    }
}

fn scaled(n: usize, seed: u64, by: f32) -> Vec<f32> {
    lcg_values(n, seed).into_iter().map(|v| v * by).collect()
}

impl GptNeoxMiniature {
    pub fn seeded() -> Self {
        let h = NEOX_HIDDEN;
        let layers = (0..NEOX_LAYERS)
            .map(|layer| {
                let s = 100 + layer as u64 * 100;
                GptNeoxLayer {
                    input_norm_w: norm_values(h, s),
                    input_norm_b: lcg_values(h, s + 1),
                    qkv_w: scaled(3 * h * h, s + 2, ATTENTION_SCALE),
                    qkv_b: lcg_values(3 * h, s + 3),
                    dense_w: lcg_values(h * h, s + 4),
                    dense_b: lcg_values(h, s + 5),
                    post_norm_w: norm_values(h, s + 6),
                    post_norm_b: lcg_values(h, s + 7),
                    up_w: scaled(NEOX_INNER * h, s + 8, MLP_SCALE),
                    up_b: lcg_values(NEOX_INNER, s + 9),
                    down_w: scaled(h * NEOX_INNER, s + 10, MLP_SCALE),
                    down_b: lcg_values(h, s + 11),
                }
            })
            .collect();
        Self {
            embed_in: lcg_values(NEOX_VOCAB * h, 1),
            layers,
            final_norm_w: norm_values(h, 3),
            final_norm_b: lcg_values(h, 4),
            embed_out: scaled(NEOX_VOCAB * h, 5, HEAD_SCALE),
        }
    }
}

pub fn miniature_gpt_neox(dir: &Path) -> GptNeoxMiniature {
    miniature_gpt_neox_with(dir, GptNeoxForm::default())
}

pub fn miniature_gpt_neox_with(dir: &Path, form: GptNeoxForm) -> GptNeoxMiniature {
    let mut config = serde_json::json!({
        "architectures": ["GPTNeoXForCausalLM"],
        "model_type": "gpt_neox",
        "bos_token_id": 0,
        "eos_token_id": 0,
        "hidden_act": "gelu",
        "hidden_size": NEOX_HIDDEN,
        "initializer_range": 0.02,
        "intermediate_size": NEOX_INNER,
        "layer_norm_eps": NEOX_EPS,
        "max_position_embeddings": NEOX_POSITIONS,
        "num_attention_heads": NEOX_HEADS,
        "num_hidden_layers": NEOX_LAYERS,
        "rotary_emb_base": NEOX_ROTARY_BASE as u64,
        "tie_word_embeddings": false,
        "torch_dtype": "float16",
        "use_cache": true,
        "vocab_size": NEOX_VOCAB
    });
    if let Some(parallel) = form.parallel {
        config["use_parallel_residual"] = serde_json::json!(parallel);
    }
    if let Some(pct) = form.rotary_pct {
        config["rotary_pct"] = serde_json::json!(pct);
    }
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();

    let model = GptNeoxMiniature::seeded();
    let (h, inner) = (NEOX_HIDDEN, NEOX_INNER);
    let mut shard = ShardBuilder::new();
    shard.push(
        "gpt_neox.embed_in.weight",
        &[NEOX_VOCAB, h],
        &model.embed_in,
    );
    shard.push(
        "gpt_neox.final_layer_norm.weight",
        &[h],
        &model.final_norm_w,
    );
    shard.push("gpt_neox.final_layer_norm.bias", &[h], &model.final_norm_b);
    if form.head {
        shard.push("embed_out.weight", &[NEOX_VOCAB, h], &model.embed_out);
    }
    for (i, l) in model.layers.iter().enumerate() {
        let b = format!("gpt_neox.layers.{i}");
        let tensors: [(&str, &[usize], &[f32]); 12] = [
            ("input_layernorm.weight", &[h], &l.input_norm_w),
            ("input_layernorm.bias", &[h], &l.input_norm_b),
            ("attention.query_key_value.weight", &[3 * h, h], &l.qkv_w),
            ("attention.query_key_value.bias", &[3 * h], &l.qkv_b),
            ("attention.dense.weight", &[h, h], &l.dense_w),
            ("attention.dense.bias", &[h], &l.dense_b),
            ("post_attention_layernorm.weight", &[h], &l.post_norm_w),
            ("post_attention_layernorm.bias", &[h], &l.post_norm_b),
            ("mlp.dense_h_to_4h.weight", &[inner, h], &l.up_w),
            ("mlp.dense_h_to_4h.bias", &[inner], &l.up_b),
            ("mlp.dense_4h_to_h.weight", &[h, inner], &l.down_w),
            ("mlp.dense_4h_to_h.bias", &[h], &l.down_b),
        ];
        for (name, shape, values) in tensors {
            shard.push(&format!("{b}.{name}"), shape, values);
        }
        if form.buffers {
            let n = NEOX_POSITIONS;
            let mask: Vec<u8> = (0..n * n).map(|e| u8::from(e % n <= e / n)).collect();
            shard.push_bytes(&format!("{b}.attention.bias"), "U8", &[1, 1, n, n], &mask);
            shard.push(&format!("{b}.attention.masked_bias"), &[], &[MASK_FILL]);
            let share = form.rotary_pct.unwrap_or(NEOX_ROTARY_PCT);
            let width = (NEOX_HEAD_DIM as f64 * share) as usize;
            let stored: Vec<f32> = (0..width / 2)
                .map(|f| form.stored_base.powf(-2.0 * f as f64 / width as f64) as f32)
                .collect();
            let name = format!("{b}.attention.rotary_emb.inv_freq");
            shard.push(&name, &[stored.len()], &stored);
        }
    }
    shard.write(dir);
    model
}
