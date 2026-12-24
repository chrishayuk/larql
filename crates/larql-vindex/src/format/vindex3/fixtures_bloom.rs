//! A BLOOM miniature in the released checkpoints' own layout: bare
//! `BloomModel` names (no `transformer.` prefix), a LayerNorm on the token
//! embeddings, Q/K/V fused inside each head in one `query_key_value`, a
//! tanh-GELU MLP, a tied head, and nothing at all that states a position.
//!
//! The head count is not a power of two, so the two series ALiBi's slopes
//! are drawn from both run.
//!
//! [`BloomMiniature`] holds the stored tensors for an independent forward.

use std::path::Path;

use super::fixtures::{lcg_values, norm_values, ShardBuilder};

pub const BLOOM_HIDDEN: usize = 24;
pub const BLOOM_LAYERS: usize = 2;
pub const BLOOM_HEADS: usize = 6;
pub const BLOOM_HEAD_DIM: usize = BLOOM_HIDDEN / BLOOM_HEADS;
pub const BLOOM_INNER: usize = 4 * BLOOM_HIDDEN;
pub const BLOOM_VOCAB: usize = 32;
pub const BLOOM_EPS: f64 = 1e-5;
pub const BLOOM_TOKENS: [u32; 10] = [3, 17, 28, 0, 11, 5, 9, 2, 30, 7];
/// The seeded values sit in ±0.05: Q/K/V, the MLP either side of its
/// activation, the norm biases and the token table are scaled so that a
/// wrong slope, a mis-split head or a skipped norm shows in the logits.
const ATTENTION_SCALE: f32 = 8.0;
const MLP_SCALE: f32 = 20.0;
const TOKEN_SCALE: f32 = 20.0;
const NORM_BIAS_SCALE: f32 = 10.0;

/// One layer's stored tensors; every projection `[out, in]`.
pub struct BloomLayer {
    pub input_norm_w: Vec<f32>,
    pub input_norm_b: Vec<f32>,
    /// `[3 * hidden, hidden]`: rows run `q0 k0 v0 q1 k1 v1 …`.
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

pub struct BloomMiniature {
    pub word_embeddings: Vec<f32>,
    pub embedding_norm_w: Vec<f32>,
    pub embedding_norm_b: Vec<f32>,
    pub layers: Vec<BloomLayer>,
    pub ln_f_w: Vec<f32>,
    pub ln_f_b: Vec<f32>,
}

/// One miniature's deliberate variations from the plain model.
#[derive(Debug, Clone, PartialEq)]
pub struct BloomForm {
    /// Keys set on the config over the plain model's; `null` leaves the
    /// key undeclared.
    pub config: serde_json::Value,
    /// What precedes every tensor name: nothing, or a
    /// `BloomForCausalLM`'s `transformer.`.
    pub prefix: &'static str,
    /// The leaves of `word_embeddings_layernorm` to ship.
    pub embedding_norm: &'static [&'static str],
}

impl Default for BloomForm {
    fn default() -> Self {
        Self {
            config: serde_json::json!({}),
            prefix: "",
            embedding_norm: &["weight", "bias"],
        }
    }
}

fn scaled(n: usize, seed: u64, by: f32) -> Vec<f32> {
    lcg_values(n, seed).into_iter().map(|v| v * by).collect()
}

impl BloomMiniature {
    pub fn seeded() -> Self {
        let h = BLOOM_HIDDEN;
        let layers = (0..BLOOM_LAYERS)
            .map(|layer| {
                let s = 100 + layer as u64 * 100;
                BloomLayer {
                    input_norm_w: norm_values(h, s),
                    input_norm_b: lcg_values(h, s + 1),
                    qkv_w: scaled(3 * h * h, s + 2, ATTENTION_SCALE),
                    qkv_b: lcg_values(3 * h, s + 3),
                    dense_w: scaled(h * h, s + 4, ATTENTION_SCALE),
                    dense_b: lcg_values(h, s + 5),
                    post_norm_w: norm_values(h, s + 6),
                    post_norm_b: lcg_values(h, s + 7),
                    up_w: scaled(BLOOM_INNER * h, s + 8, MLP_SCALE),
                    up_b: lcg_values(BLOOM_INNER, s + 9),
                    down_w: scaled(h * BLOOM_INNER, s + 10, MLP_SCALE),
                    down_b: lcg_values(h, s + 11),
                }
            })
            .collect();
        Self {
            word_embeddings: scaled(BLOOM_VOCAB * h, 1, TOKEN_SCALE),
            embedding_norm_w: norm_values(h, 2),
            embedding_norm_b: scaled(h, 3, NORM_BIAS_SCALE),
            layers,
            ln_f_w: norm_values(h, 4),
            ln_f_b: lcg_values(h, 5),
        }
    }
}

pub fn miniature_bloom(dir: &Path) -> BloomMiniature {
    miniature_bloom_with(dir, BloomForm::default())
}

pub fn miniature_bloom_with(dir: &Path, form: BloomForm) -> BloomMiniature {
    let mut config = serde_json::json!({
        "architectures": ["BloomForCausalLM"],
        "model_type": "bloom",
        "apply_residual_connection_post_layernorm": false,
        "attention_dropout": 0.0,
        "attention_softmax_in_fp32": true,
        "bias_dropout_fusion": true,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "hidden_dropout": 0.0,
        "initializer_range": 0.02,
        "layer_norm_epsilon": BLOOM_EPS,
        "masked_softmax_fusion": true,
        "n_embed": BLOOM_HIDDEN,
        "n_inner": serde_json::Value::Null,
        "n_layer": BLOOM_LAYERS,
        "num_attention_heads": BLOOM_HEADS,
        "offset_alibi": 100,
        "pad_token_id": 3,
        "pretraining_tp": 1,
        "skip_bias_add": true,
        "skip_bias_add_qkv": false,
        "unk_token_id": 0,
        "use_cache": true,
        "vocab_size": BLOOM_VOCAB
    });
    let keys = config.as_object_mut().expect("an object literal");
    for (key, value) in form.config.as_object().expect("config overrides") {
        if value.is_null() {
            keys.remove(key);
        } else {
            keys.insert(key.clone(), value.clone());
        }
    }
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();

    let model = BloomMiniature::seeded();
    let (h, inner, prefix) = (BLOOM_HIDDEN, BLOOM_INNER, form.prefix);
    let mut shard = ShardBuilder::new();
    shard.push(
        &format!("{prefix}word_embeddings.weight"),
        &[BLOOM_VOCAB, h],
        &model.word_embeddings,
    );
    for (leaf, values) in [
        ("weight", &model.embedding_norm_w),
        ("bias", &model.embedding_norm_b),
    ] {
        if form.embedding_norm.contains(&leaf) {
            let name = format!("{prefix}word_embeddings_layernorm.{leaf}");
            shard.push(&name, &[h], values);
        }
    }
    shard.push(&format!("{prefix}ln_f.weight"), &[h], &model.ln_f_w);
    shard.push(&format!("{prefix}ln_f.bias"), &[h], &model.ln_f_b);
    for (i, l) in model.layers.iter().enumerate() {
        let tensors: [(&str, &[usize], &[f32]); 12] = [
            ("input_layernorm.weight", &[h], &l.input_norm_w),
            ("input_layernorm.bias", &[h], &l.input_norm_b),
            (
                "self_attention.query_key_value.weight",
                &[3 * h, h],
                &l.qkv_w,
            ),
            ("self_attention.query_key_value.bias", &[3 * h], &l.qkv_b),
            ("self_attention.dense.weight", &[h, h], &l.dense_w),
            ("self_attention.dense.bias", &[h], &l.dense_b),
            ("post_attention_layernorm.weight", &[h], &l.post_norm_w),
            ("post_attention_layernorm.bias", &[h], &l.post_norm_b),
            ("mlp.dense_h_to_4h.weight", &[inner, h], &l.up_w),
            ("mlp.dense_h_to_4h.bias", &[inner], &l.up_b),
            ("mlp.dense_4h_to_h.weight", &[h, inner], &l.down_w),
            ("mlp.dense_4h_to_h.bias", &[h], &l.down_b),
        ];
        for (name, shape, values) in tensors {
            shard.push(&format!("{prefix}h.{i}.{name}"), shape, values);
        }
    }
    shard.write(dir);
    model
}
