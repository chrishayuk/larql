//! A dense Gemma 4 miniature whose last layers read earlier layers' keys
//! and values, as the E2B and E4B checkpoints do.

use super::fixtures::{lcg_values, norm_values, ShardBuilder};
use std::path::Path;

pub(crate) const SHARED_HIDDEN: usize = 32;
pub(crate) const SHARED_INNER: usize = 48;
pub(crate) const SHARED_VOCAB: usize = 40;
pub(crate) const SHARED_Q_HEADS: usize = 4;
pub(crate) const SHARED_KV_HEADS: usize = 2;
pub(crate) const SHARED_HEAD_DIM: usize = 8;
/// Shorter than the token run, so a row leaves the window mid-run.
pub(crate) const SHARED_WINDOW: usize = 3;
pub(crate) const SLIDING_THETA: f64 = 10_000.0;
pub(crate) const FULL_THETA: f64 = 1_000_000.0;
pub(crate) const SHARED_EPS: f64 = 1e-6;
pub(crate) const SHARED_TOKENS: [u32; 7] = [3, 17, 28, 0, 11, 39, 5];
/// `true` = full attention.
pub(crate) const SHARED_FULL: [bool; 6] = [false, true, false, true, false, true];
pub(crate) const READERS: usize = 2;
/// The last layer of each type that computes its own rows.
pub(crate) const SOURCES: [Option<usize>; 6] = [None, None, None, None, Some(2), Some(3)];

/// What the fixture writes, and one deliberate change.
#[derive(Clone, Copy)]
pub(crate) struct SharedForm {
    /// Write the readers' own K, V and key norm, which the model never uses.
    pub unused: bool,
    /// Another set of values for those three tensors.
    pub unused_seed: u64,
    /// `num_kv_shared_layers`.
    pub readers: usize,
    /// `hidden_size_per_layer_input`: 0 writes no stream.
    pub stream: usize,
    /// Write each layer's output scalar.
    pub scaled: bool,
}

impl Default for SharedForm {
    fn default() -> Self {
        Self {
            unused: true,
            unused_seed: 0,
            readers: READERS,
            stream: 0,
            scaled: false,
        }
    }
}

/// One layer's weights as written.
pub(crate) struct SharedLayer {
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub o: Vec<f32>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    /// Pre-attention, post-attention, pre-FFN, post-FFN.
    pub norms: [Vec<f32>; 4],
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub down: Vec<f32>,
    /// The gate, projection and norm of the layer's read of the stream.
    pub layer_input: Option<[Vec<f32>; 3]>,
    pub scalar: Option<f32>,
}

pub(crate) struct SharedMiniature {
    pub embed: Vec<f32>,
    pub layers: Vec<SharedLayer>,
    pub final_norm: Vec<f32>,
    pub stream: Option<StreamWeights>,
}

/// What builds the per-layer input stream.
pub(crate) struct StreamWeights {
    pub width: usize,
    pub table: Vec<f32>,
    pub projection: Vec<f32>,
    pub norm: Vec<f32>,
}

pub(crate) fn miniature_gemma4_shared(dir: &Path, form: SharedForm) -> SharedMiniature {
    let layers = SHARED_FULL.len();
    let layer_types: Vec<&str> = SHARED_FULL
        .iter()
        .map(|full| {
            if *full {
                "full_attention"
            } else {
                "sliding_attention"
            }
        })
        .collect();
    let config = serde_json::json!({
        "architectures": ["Gemma4ForConditionalGeneration"],
        "dtype": "float32",
        "model_type": "gemma4",
        "tie_word_embeddings": true,
        "text_config": {
            "model_type": "gemma4_text",
            "hidden_size": SHARED_HIDDEN,
            "num_hidden_layers": layers,
            "intermediate_size": SHARED_INNER,
            "num_attention_heads": SHARED_Q_HEADS,
            "num_key_value_heads": SHARED_KV_HEADS,
            "head_dim": SHARED_HEAD_DIM,
            "attention_bias": false,
            "hidden_activation": "gelu_pytorch_tanh",
            "hidden_size_per_layer_input": form.stream,
            "vocab_size_per_layer_input": SHARED_VOCAB,
            "use_double_wide_mlp": false,
            "num_kv_shared_layers": form.readers,
            "vocab_size": SHARED_VOCAB,
            "sliding_window": SHARED_WINDOW,
            "rms_norm_eps": SHARED_EPS,
            "rope_parameters": {
                "full_attention": { "rope_theta": FULL_THETA, "rope_type": "default" },
                "sliding_attention": { "rope_theta": SLIDING_THETA, "rope_type": "default" }
            },
            "layer_types": layer_types,
            "tie_word_embeddings": true
        }
    });
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();

    let mut shard = ShardBuilder::new();
    let embed = lcg_values(SHARED_VOCAB * SHARED_HIDDEN, 1);
    let final_norm = norm_values(SHARED_HIDDEN, 2);
    shard.push(
        "model.language_model.embed_tokens.weight",
        &[SHARED_VOCAB, SHARED_HIDDEN],
        &embed,
    );
    shard.push(
        "model.language_model.norm.weight",
        &[SHARED_HIDDEN],
        &final_norm,
    );

    let all = layers * form.stream;
    let stream = (form.stream > 0).then(|| StreamWeights {
        width: form.stream,
        table: lcg_values(SHARED_VOCAB * all, 3),
        projection: lcg_values(all * SHARED_HIDDEN, 4),
        norm: norm_values(form.stream, 5),
    });
    if let Some(stream) = &stream {
        for (name, shape, values) in [
            (
                "embed_tokens_per_layer",
                &[SHARED_VOCAB, all][..],
                &stream.table,
            ),
            (
                "per_layer_model_projection",
                &[all, SHARED_HIDDEN],
                &stream.projection,
            ),
            ("per_layer_projection_norm", &[form.stream], &stream.norm),
        ] {
            shard.push(
                &format!("model.language_model.{name}.weight"),
                shape,
                values,
            );
        }
    }

    let q_rows = SHARED_Q_HEADS * SHARED_HEAD_DIM;
    let kv_rows = SHARED_KV_HEADS * SHARED_HEAD_DIM;
    let mut written = Vec::with_capacity(layers);
    for layer in 0..layers {
        let reads = layer >= layers - form.readers;
        let seed = 700 + layer as u64 * 40;
        let own = if reads { seed + form.unused_seed } else { seed };
        let weights = SharedLayer {
            q: lcg_values(q_rows * SHARED_HIDDEN, seed),
            k: lcg_values(kv_rows * SHARED_HIDDEN, own + 1),
            v: lcg_values(kv_rows * SHARED_HIDDEN, own + 2),
            o: lcg_values(SHARED_HIDDEN * q_rows, seed + 3),
            q_norm: norm_values(SHARED_HEAD_DIM, seed + 4),
            k_norm: norm_values(SHARED_HEAD_DIM, own + 5),
            norms: std::array::from_fn(|i| norm_values(SHARED_HIDDEN, seed + 6 + i as u64)),
            gate: lcg_values(SHARED_INNER * SHARED_HIDDEN, seed + 10),
            up: lcg_values(SHARED_INNER * SHARED_HIDDEN, seed + 11),
            down: lcg_values(SHARED_HIDDEN * SHARED_INNER, seed + 12),
            layer_input: (form.stream > 0).then(|| {
                [
                    lcg_values(form.stream * SHARED_HIDDEN, seed + 13),
                    lcg_values(SHARED_HIDDEN * form.stream, seed + 14),
                    norm_values(SHARED_HIDDEN, seed + 15),
                ]
            }),
            scalar: form.scaled.then_some(0.5 + layer as f32 * 0.125),
        };
        if let Some(scalar) = weights.scalar {
            let name = format!("model.language_model.layers.{layer}.layer_scalar");
            shard.push(&name, &[1], &[scalar]);
        }
        let mut push = |name: &str, shape: &[usize], values: &[f32]| {
            shard.push(
                &format!("model.language_model.layers.{layer}.{name}.weight"),
                shape,
                values,
            )
        };
        push("self_attn.q_proj", &[q_rows, SHARED_HIDDEN], &weights.q);
        push("self_attn.o_proj", &[SHARED_HIDDEN, q_rows], &weights.o);
        push("self_attn.q_norm", &[SHARED_HEAD_DIM], &weights.q_norm);
        if !reads || form.unused {
            push("self_attn.k_proj", &[kv_rows, SHARED_HIDDEN], &weights.k);
            push("self_attn.v_proj", &[kv_rows, SHARED_HIDDEN], &weights.v);
            push("self_attn.k_norm", &[SHARED_HEAD_DIM], &weights.k_norm);
        }
        for (name, values) in [
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ]
        .iter()
        .zip(&weights.norms)
        {
            push(name, &[SHARED_HIDDEN], values);
        }
        push(
            "mlp.gate_proj",
            &[SHARED_INNER, SHARED_HIDDEN],
            &weights.gate,
        );
        push("mlp.up_proj", &[SHARED_INNER, SHARED_HIDDEN], &weights.up);
        push(
            "mlp.down_proj",
            &[SHARED_HIDDEN, SHARED_INNER],
            &weights.down,
        );
        if let Some([gate, projection, norm]) = &weights.layer_input {
            push("per_layer_input_gate", &[form.stream, SHARED_HIDDEN], gate);
            push(
                "per_layer_projection",
                &[SHARED_HIDDEN, form.stream],
                projection,
            );
            push("post_per_layer_input_norm", &[SHARED_HIDDEN], norm);
        }
        written.push(weights);
    }
    shard.write(dir);
    SharedMiniature {
        embed,
        layers: written,
        final_norm,
        stream,
    }
}
