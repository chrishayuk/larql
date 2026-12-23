//! A GPT-1 miniature in Hugging Face's own `OpenAIGPTLMHeadModel` layout:
//! GPT-2's `Conv1D` tensors, unprefixed, under a block whose norms act on
//! the carrier after each residual add, with no final norm, `afn` naming
//! the activation in GPT-1's own words, and the head tied to
//! `tokens_embed`.
//!
//! [`OpenAiGptMiniature`] holds the stored tensors for an independent
//! forward.

use std::path::Path;

use super::fixtures::{lcg_values, norm_values, ShardBuilder};

pub const GPT1_HIDDEN: usize = 16;
pub const GPT1_LAYERS: usize = 2;
pub const GPT1_HEADS: usize = 4;
pub const GPT1_HEAD_DIM: usize = GPT1_HIDDEN / GPT1_HEADS;
pub const GPT1_INNER: usize = 4 * GPT1_HIDDEN;
pub const GPT1_VOCAB: usize = 32;
pub const GPT1_POSITIONS: usize = 16;
pub const GPT1_EPS: f64 = 1e-5;
pub const GPT1_TOKENS: [u32; 8] = [3, 17, 28, 0, 11, 5, 9, 2];
/// The seeded values sit in ±0.05: the tables, and the MLP either side of
/// its activation, are scaled so that dropping a position row or swapping
/// the two GELUs shows in the logits.
const TOKEN_SCALE: f32 = 20.0;
const POSITION_SCALE: f32 = 10.0;
const MLP_SCALE: f32 = 20.0;

/// One layer's stored tensors; every projection `[in, out]`.
pub struct OpenAiGptLayer {
    pub c_attn_w: Vec<f32>,
    pub c_attn_b: Vec<f32>,
    pub attn_c_proj_w: Vec<f32>,
    pub attn_c_proj_b: Vec<f32>,
    pub ln_1_w: Vec<f32>,
    pub ln_1_b: Vec<f32>,
    pub c_fc_w: Vec<f32>,
    pub c_fc_b: Vec<f32>,
    pub mlp_c_proj_w: Vec<f32>,
    pub mlp_c_proj_b: Vec<f32>,
    pub ln_2_w: Vec<f32>,
    pub ln_2_b: Vec<f32>,
}

pub struct OpenAiGptMiniature {
    pub tokens_embed: Vec<f32>,
    pub positions_embed: Vec<f32>,
    pub layers: Vec<OpenAiGptLayer>,
}

/// One miniature's deliberate variations from the plain model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpenAiGptForm {
    /// Declare `afn`; a silent config runs the class default.
    pub afn: Option<&'static str>,
    /// Ship the registered causal-mask buffer, as the hub checkpoint does.
    pub buffers: bool,
    /// Ship an `ln_f`, which GPT-1 does not have.
    pub final_norm: bool,
}

impl Default for OpenAiGptForm {
    fn default() -> Self {
        Self {
            afn: Some("gelu"),
            buffers: true,
            final_norm: false,
        }
    }
}

fn scaled(n: usize, seed: u64, by: f32) -> Vec<f32> {
    lcg_values(n, seed).into_iter().map(|v| v * by).collect()
}

impl OpenAiGptMiniature {
    pub fn seeded() -> Self {
        let h = GPT1_HIDDEN;
        let layers = (0..GPT1_LAYERS)
            .map(|layer| {
                let s = 100 + layer as u64 * 100;
                OpenAiGptLayer {
                    c_attn_w: lcg_values(h * 3 * h, s),
                    c_attn_b: lcg_values(3 * h, s + 1),
                    attn_c_proj_w: lcg_values(h * h, s + 2),
                    attn_c_proj_b: lcg_values(h, s + 3),
                    ln_1_w: norm_values(h, s + 4),
                    ln_1_b: lcg_values(h, s + 5),
                    c_fc_w: scaled(h * GPT1_INNER, s + 6, MLP_SCALE),
                    c_fc_b: lcg_values(GPT1_INNER, s + 7),
                    mlp_c_proj_w: scaled(GPT1_INNER * h, s + 8, MLP_SCALE),
                    mlp_c_proj_b: lcg_values(h, s + 9),
                    ln_2_w: norm_values(h, s + 10),
                    ln_2_b: lcg_values(h, s + 11),
                }
            })
            .collect();
        Self {
            tokens_embed: scaled(GPT1_VOCAB * h, 1, TOKEN_SCALE),
            positions_embed: scaled(GPT1_POSITIONS * h, 2, POSITION_SCALE),
            layers,
        }
    }
}

pub fn miniature_openai_gpt(dir: &Path) -> OpenAiGptMiniature {
    miniature_openai_gpt_with(dir, OpenAiGptForm::default())
}

pub fn miniature_openai_gpt_with(dir: &Path, form: OpenAiGptForm) -> OpenAiGptMiniature {
    let mut config = serde_json::json!({
        "architectures": ["OpenAIGPTLMHeadModel"],
        "model_type": "openai-gpt",
        "attn_pdrop": 0.1,
        "embd_pdrop": 0.1,
        "initializer_range": 0.02,
        "layer_norm_epsilon": GPT1_EPS,
        "n_ctx": GPT1_POSITIONS,
        "n_embd": GPT1_HIDDEN,
        "n_head": GPT1_HEADS,
        "n_layer": GPT1_LAYERS,
        "n_positions": GPT1_POSITIONS,
        "n_special": 0,
        "predict_special_tokens": true,
        "resid_pdrop": 0.1,
        "summary_activation": null,
        "summary_first_dropout": 0.1,
        "summary_proj_to_labels": true,
        "summary_type": "cls_index",
        "summary_use_proj": true,
        "vocab_size": GPT1_VOCAB
    });
    if let Some(afn) = form.afn {
        config["afn"] = serde_json::json!(afn);
    }
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();

    let model = OpenAiGptMiniature::seeded();
    let (h, inner) = (GPT1_HIDDEN, GPT1_INNER);
    let mut shard = ShardBuilder::new();
    shard.push("tokens_embed.weight", &[GPT1_VOCAB, h], &model.tokens_embed);
    shard.push(
        "positions_embed.weight",
        &[GPT1_POSITIONS, h],
        &model.positions_embed,
    );
    for (i, l) in model.layers.iter().enumerate() {
        let tensors: [(&str, &[usize], &[f32]); 12] = [
            ("attn.c_attn.weight", &[h, 3 * h], &l.c_attn_w),
            ("attn.c_attn.bias", &[3 * h], &l.c_attn_b),
            ("attn.c_proj.weight", &[h, h], &l.attn_c_proj_w),
            ("attn.c_proj.bias", &[h], &l.attn_c_proj_b),
            ("ln_1.weight", &[h], &l.ln_1_w),
            ("ln_1.bias", &[h], &l.ln_1_b),
            ("mlp.c_fc.weight", &[h, inner], &l.c_fc_w),
            ("mlp.c_fc.bias", &[inner], &l.c_fc_b),
            ("mlp.c_proj.weight", &[inner, h], &l.mlp_c_proj_w),
            ("mlp.c_proj.bias", &[h], &l.mlp_c_proj_b),
            ("ln_2.weight", &[h], &l.ln_2_w),
            ("ln_2.bias", &[h], &l.ln_2_b),
        ];
        for (name, shape, values) in tensors {
            shard.push(&format!("h.{i}.{name}"), shape, values);
        }
        if form.buffers {
            let n = GPT1_POSITIONS;
            let mask: Vec<f32> = (0..n * n)
                .map(|e| f32::from(u8::from(e % n <= e / n)))
                .collect();
            shard.push(&format!("h.{i}.attn.bias"), &[1, 1, n, n], &mask);
        }
    }
    if form.final_norm {
        shard.push("ln_f.weight", &[h], &norm_values(h, 3));
        shard.push("ln_f.bias", &[h], &lcg_values(h, 4));
    }
    shard.write(dir);
    model
}
