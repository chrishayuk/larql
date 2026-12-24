//! A GPT-J miniature in the reference's own layout: one norm per layer,
//! separate unbiased Q, K, V and output projections, a biased tanh-GELU
//! MLP, an untied head with a bias, and the two buffers older checkpoints
//! carry.
//!
//! Half of each head rotates, so a rotary over the wrong dimensions, or at
//! the wrong width's frequencies, differs from the right one.
//!
//! [`GptJMiniature`] holds the stored tensors for an independent forward.

use std::path::Path;

use super::fixtures::{lcg_values, norm_values, ShardBuilder};

pub const GPTJ_HIDDEN: usize = 24;
pub const GPTJ_LAYERS: usize = 2;
pub const GPTJ_HEADS: usize = 3;
pub const GPTJ_HEAD_DIM: usize = GPTJ_HIDDEN / GPTJ_HEADS;
pub const GPTJ_ROTARY_DIM: usize = GPTJ_HEAD_DIM / 2;
pub const GPTJ_ROTARY_BASE: f64 = 10_000.0;
pub const GPTJ_INNER: usize = 4 * GPTJ_HIDDEN;
pub const GPTJ_VOCAB: usize = 32;
pub const GPTJ_POSITIONS: usize = 16;
pub const GPTJ_EPS: f64 = 1e-5;
pub const GPTJ_TOKENS: [u32; 10] = [3, 17, 28, 0, 11, 5, 9, 2, 30, 7];
/// What `GPTJAttention` registers as `masked_bias`.
const MASK_FILL: f32 = -1e9;
/// The seeded values sit in ±0.05: scaled so that a wrong rotation, a
/// branch read in the wrong place or a dropped bias shows in the logits.
const ATTENTION_SCALE: f32 = 8.0;
const MLP_SCALE: f32 = 20.0;
const HEAD_SCALE: f32 = 20.0;

/// One layer's stored tensors; every projection `[out, in]`.
pub struct GptJLayer {
    pub ln_1_w: Vec<f32>,
    pub ln_1_b: Vec<f32>,
    pub q_w: Vec<f32>,
    pub k_w: Vec<f32>,
    pub v_w: Vec<f32>,
    pub out_w: Vec<f32>,
    pub fc_in_w: Vec<f32>,
    pub fc_in_b: Vec<f32>,
    pub fc_out_w: Vec<f32>,
    pub fc_out_b: Vec<f32>,
}

pub struct GptJMiniature {
    pub wte: Vec<f32>,
    pub layers: Vec<GptJLayer>,
    pub ln_f_w: Vec<f32>,
    pub ln_f_b: Vec<f32>,
    pub lm_head_w: Vec<f32>,
    pub lm_head_b: Vec<f32>,
}

/// One miniature's deliberate variations from the plain model.
#[derive(Debug, Clone, PartialEq)]
pub struct GptJForm {
    /// Keys set on the config over the plain model's. `null` is written as
    /// `null`: GPT-J reads it, and not as silence.
    pub config: serde_json::Value,
    /// Keys left out of the config.
    pub silent: &'static [&'static str],
    /// The leaves of `lm_head` to ship.
    pub head: &'static [&'static str],
    /// Ship an `ln_2` in every layer.
    pub second_norm: bool,
}

impl Default for GptJForm {
    fn default() -> Self {
        Self {
            config: serde_json::json!({}),
            silent: &[],
            head: &["weight", "bias"],
            second_norm: false,
        }
    }
}

fn scaled(n: usize, seed: u64, by: f32) -> Vec<f32> {
    lcg_values(n, seed).into_iter().map(|v| v * by).collect()
}

impl GptJMiniature {
    pub fn seeded() -> Self {
        let h = GPTJ_HIDDEN;
        let layers = (0..GPTJ_LAYERS)
            .map(|layer| {
                let s = 100 + layer as u64 * 100;
                GptJLayer {
                    ln_1_w: norm_values(h, s),
                    ln_1_b: lcg_values(h, s + 1),
                    q_w: scaled(h * h, s + 2, ATTENTION_SCALE),
                    k_w: scaled(h * h, s + 3, ATTENTION_SCALE),
                    v_w: scaled(h * h, s + 4, ATTENTION_SCALE),
                    out_w: scaled(h * h, s + 5, ATTENTION_SCALE),
                    fc_in_w: scaled(GPTJ_INNER * h, s + 6, MLP_SCALE),
                    fc_in_b: lcg_values(GPTJ_INNER, s + 7),
                    fc_out_w: scaled(h * GPTJ_INNER, s + 8, MLP_SCALE),
                    fc_out_b: lcg_values(h, s + 9),
                }
            })
            .collect();
        Self {
            wte: scaled(GPTJ_VOCAB * h, 1, HEAD_SCALE),
            layers,
            ln_f_w: norm_values(h, 2),
            ln_f_b: lcg_values(h, 3),
            lm_head_w: scaled(GPTJ_VOCAB * h, 4, HEAD_SCALE),
            lm_head_b: scaled(GPTJ_VOCAB, 5, HEAD_SCALE),
        }
    }
}

pub fn miniature_gptj(dir: &Path) -> GptJMiniature {
    miniature_gptj_with(dir, GptJForm::default())
}

pub fn miniature_gptj_with(dir: &Path, form: GptJForm) -> GptJMiniature {
    let mut config = serde_json::json!({
        "architectures": ["GPTJForCausalLM"],
        "model_type": "gptj",
        "activation_function": "gelu_new",
        "attn_pdrop": 0.0,
        "bos_token_id": 0,
        "embd_pdrop": 0.0,
        "eos_token_id": 0,
        "initializer_range": 0.02,
        "layer_norm_epsilon": GPTJ_EPS,
        "n_embd": GPTJ_HIDDEN,
        "n_head": GPTJ_HEADS,
        "n_inner": serde_json::Value::Null,
        "n_layer": GPTJ_LAYERS,
        "n_positions": GPTJ_POSITIONS,
        "resid_pdrop": 0.0,
        "rotary_dim": GPTJ_ROTARY_DIM,
        "tie_word_embeddings": false,
        "use_cache": true,
        "vocab_size": GPTJ_VOCAB
    });
    let keys = config.as_object_mut().expect("an object literal");
    for (key, value) in form.config.as_object().expect("config overrides") {
        keys.insert(key.clone(), value.clone());
    }
    for key in form.silent {
        keys.remove(*key);
    }
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();

    let model = GptJMiniature::seeded();
    let (h, inner) = (GPTJ_HIDDEN, GPTJ_INNER);
    let mut shard = ShardBuilder::new();
    shard.push("transformer.wte.weight", &[GPTJ_VOCAB, h], &model.wte);
    shard.push("transformer.ln_f.weight", &[h], &model.ln_f_w);
    shard.push("transformer.ln_f.bias", &[h], &model.ln_f_b);
    if form.head.contains(&"weight") {
        shard.push("lm_head.weight", &[GPTJ_VOCAB, h], &model.lm_head_w);
    }
    if form.head.contains(&"bias") {
        shard.push("lm_head.bias", &[GPTJ_VOCAB], &model.lm_head_b);
    }
    for (i, l) in model.layers.iter().enumerate() {
        let b = format!("transformer.h.{i}");
        let tensors: [(&str, &[usize], &[f32]); 10] = [
            ("ln_1.weight", &[h], &l.ln_1_w),
            ("ln_1.bias", &[h], &l.ln_1_b),
            ("attn.q_proj.weight", &[h, h], &l.q_w),
            ("attn.k_proj.weight", &[h, h], &l.k_w),
            ("attn.v_proj.weight", &[h, h], &l.v_w),
            ("attn.out_proj.weight", &[h, h], &l.out_w),
            ("mlp.fc_in.weight", &[inner, h], &l.fc_in_w),
            ("mlp.fc_in.bias", &[inner], &l.fc_in_b),
            ("mlp.fc_out.weight", &[h, inner], &l.fc_out_w),
            ("mlp.fc_out.bias", &[h], &l.fc_out_b),
        ];
        for (name, shape, values) in tensors {
            shard.push(&format!("{b}.{name}"), shape, values);
        }
        if form.second_norm {
            shard.push(&format!("{b}.ln_2.weight"), &[h], &l.ln_1_w);
            shard.push(&format!("{b}.ln_2.bias"), &[h], &l.ln_1_b);
        }
        let n = GPTJ_POSITIONS;
        let mask: Vec<u8> = (0..n * n).map(|e| u8::from(e % n <= e / n)).collect();
        shard.push_bytes(&format!("{b}.attn.bias"), "U8", &[1, 1, n, n], &mask);
        shard.push(&format!("{b}.attn.masked_bias"), &[], &[MASK_FILL]);
    }
    shard.write(dir);
    model
}
