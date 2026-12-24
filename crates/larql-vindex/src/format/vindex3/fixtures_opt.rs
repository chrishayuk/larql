//! An OPT miniature in Hugging Face's own `OPTForCausalLM` layout: separate
//! `nn.Linear` projections with a bias on each, a ReLU MLP, a learned
//! position table two rows longer than the positions it serves, and a head
//! tied to `embed_tokens`.
//!
//! [`OptMiniature`] holds the stored tensors for an independent forward.

use std::path::Path;

use super::fixtures::{lcg_values, norm_values, ShardBuilder};

pub const OPT_HIDDEN: usize = 16;
pub const OPT_LAYERS: usize = 2;
pub const OPT_HEADS: usize = 4;
pub const OPT_HEAD_DIM: usize = OPT_HIDDEN / OPT_HEADS;
/// Not `4 * hidden`, so a width derived rather than read shows.
pub const OPT_INNER: usize = 40;
pub const OPT_VOCAB: usize = 32;
pub const OPT_POSITIONS: usize = 16;
/// Rows of the stored table before position 0's.
pub const OPT_ROW_OFFSET: usize = 2;
pub const OPT_EPS: f64 = 1e-5;
pub const OPT_TOKENS: [u32; 8] = [3, 17, 28, 0, 11, 5, 9, 2];
/// The seeded values sit in ±0.05: the tables, and the MLP either side of
/// its activation, are scaled so that a shifted position row or another
/// activation shows in the logits.
const TOKEN_SCALE: f32 = 20.0;
const POSITION_SCALE: f32 = 10.0;
const MLP_SCALE: f32 = 20.0;
const PROJECTION_SCALE: f32 = 20.0;

/// One layer's stored tensors; every projection `[out, in]`.
pub struct OptLayer {
    pub q_w: Vec<f32>,
    pub q_b: Vec<f32>,
    pub k_w: Vec<f32>,
    pub k_b: Vec<f32>,
    pub v_w: Vec<f32>,
    pub v_b: Vec<f32>,
    pub o_w: Vec<f32>,
    pub o_b: Vec<f32>,
    pub attn_norm_w: Vec<f32>,
    pub attn_norm_b: Vec<f32>,
    pub fc1_w: Vec<f32>,
    pub fc1_b: Vec<f32>,
    pub fc2_w: Vec<f32>,
    pub fc2_b: Vec<f32>,
    pub ffn_norm_w: Vec<f32>,
    pub ffn_norm_b: Vec<f32>,
}

pub struct OptMiniature {
    /// Width of one `embed_tokens` row.
    pub token_width: usize,
    /// `[OPT_VOCAB, token_width]`.
    pub embed_tokens: Vec<f32>,
    /// `[hidden, token_width]`, shipped when the form says so.
    pub project_in: Vec<f32>,
    /// `[token_width, hidden]`, shipped beside it.
    pub project_out: Vec<f32>,
    /// `[OPT_POSITIONS + OPT_ROW_OFFSET, hidden]`.
    pub embed_positions: Vec<f32>,
    pub layers: Vec<OptLayer>,
    pub final_norm_w: Vec<f32>,
    pub final_norm_b: Vec<f32>,
}

/// One miniature's deliberate variations from the plain model.
#[derive(Debug, Clone, PartialEq)]
pub struct OptForm {
    /// Keys set on the config over the plain model's; `null` leaves the
    /// key undeclared.
    pub config: serde_json::Value,
    /// Ship the projection biases.
    pub biases: bool,
    /// Ship the stack's final norm.
    pub final_norm: bool,
    /// Rows the shipped position table holds.
    pub position_rows: usize,
    /// Width of the shipped token table. The config is left to say so.
    pub token_width: usize,
    /// Ship `project_in` and `project_out`.
    pub projections: bool,
}

impl Default for OptForm {
    fn default() -> Self {
        Self {
            config: serde_json::json!({}),
            biases: true,
            final_norm: true,
            position_rows: OPT_POSITIONS + OPT_ROW_OFFSET,
            token_width: OPT_HIDDEN,
            projections: false,
        }
    }
}

fn scaled(n: usize, seed: u64, by: f32) -> Vec<f32> {
    lcg_values(n, seed).into_iter().map(|v| v * by).collect()
}

impl OptMiniature {
    pub fn seeded(token_width: usize) -> Self {
        let h = OPT_HIDDEN;
        let layers = (0..OPT_LAYERS)
            .map(|layer| {
                let s = 100 + layer as u64 * 100;
                OptLayer {
                    q_w: lcg_values(h * h, s),
                    q_b: lcg_values(h, s + 1),
                    k_w: lcg_values(h * h, s + 2),
                    k_b: lcg_values(h, s + 3),
                    v_w: lcg_values(h * h, s + 4),
                    v_b: lcg_values(h, s + 5),
                    o_w: lcg_values(h * h, s + 6),
                    o_b: lcg_values(h, s + 7),
                    attn_norm_w: norm_values(h, s + 8),
                    attn_norm_b: lcg_values(h, s + 9),
                    fc1_w: scaled(OPT_INNER * h, s + 10, MLP_SCALE),
                    fc1_b: lcg_values(OPT_INNER, s + 11),
                    fc2_w: scaled(h * OPT_INNER, s + 12, MLP_SCALE),
                    fc2_b: lcg_values(h, s + 13),
                    ffn_norm_w: norm_values(h, s + 14),
                    ffn_norm_b: lcg_values(h, s + 15),
                }
            })
            .collect();
        Self {
            token_width,
            embed_tokens: scaled(OPT_VOCAB * token_width, 1, TOKEN_SCALE),
            project_in: scaled(h * token_width, 5, PROJECTION_SCALE),
            project_out: scaled(token_width * h, 6, PROJECTION_SCALE),
            embed_positions: scaled((OPT_POSITIONS + OPT_ROW_OFFSET) * h, 2, POSITION_SCALE),
            layers,
            final_norm_w: norm_values(h, 3),
            final_norm_b: lcg_values(h, 4),
        }
    }
}

pub fn miniature_opt(dir: &Path) -> OptMiniature {
    miniature_opt_with(dir, OptForm::default())
}

pub fn miniature_opt_with(dir: &Path, form: OptForm) -> OptMiniature {
    let mut config = serde_json::json!({
        "architectures": ["OPTForCausalLM"],
        "model_type": "opt",
        "_remove_final_layer_norm": false,
        "activation_dropout": 0.0,
        "activation_function": "relu",
        "attention_dropout": 0.0,
        "bos_token_id": 2,
        "do_layer_norm_before": true,
        "dropout": 0.1,
        "eos_token_id": 2,
        "ffn_dim": OPT_INNER,
        "hidden_size": OPT_HIDDEN,
        "init_std": 0.02,
        "layerdrop": 0.0,
        "max_position_embeddings": OPT_POSITIONS,
        "num_attention_heads": OPT_HEADS,
        "num_hidden_layers": OPT_LAYERS,
        "pad_token_id": 1,
        "prefix": "</s>",
        "torch_dtype": "float16",
        "use_cache": true,
        "vocab_size": OPT_VOCAB,
        "word_embed_proj_dim": OPT_HIDDEN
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

    let model = OptMiniature::seeded(form.token_width);
    let (h, inner) = (OPT_HIDDEN, OPT_INNER);
    let mut shard = ShardBuilder::new();
    shard.push(
        "model.decoder.embed_tokens.weight",
        &[OPT_VOCAB, form.token_width],
        &model.embed_tokens,
    );
    if form.projections {
        let w = form.token_width;
        for (name, shape, values) in [
            ("project_in", [h, w], &model.project_in),
            ("project_out", [w, h], &model.project_out),
        ] {
            shard.push(&format!("model.decoder.{name}.weight"), &shape, values);
        }
    }
    shard.push(
        "model.decoder.embed_positions.weight",
        &[form.position_rows, h],
        &model.embed_positions[..form.position_rows * h],
    );
    if form.final_norm {
        let name = "model.decoder.final_layer_norm";
        shard.push(&format!("{name}.weight"), &[h], &model.final_norm_w);
        shard.push(&format!("{name}.bias"), &[h], &model.final_norm_b);
    }
    for (i, l) in model.layers.iter().enumerate() {
        let b = format!("model.decoder.layers.{i}");
        let weights: [(&str, &[usize], &[f32]); 6] = [
            ("self_attn.q_proj", &[h, h], &l.q_w),
            ("self_attn.k_proj", &[h, h], &l.k_w),
            ("self_attn.v_proj", &[h, h], &l.v_w),
            ("self_attn.out_proj", &[h, h], &l.o_w),
            ("fc1", &[inner, h], &l.fc1_w),
            ("fc2", &[h, inner], &l.fc2_w),
        ];
        for (name, shape, values) in weights {
            shard.push(&format!("{b}.{name}.weight"), shape, values);
        }
        if form.biases {
            let biases: [(&str, &[f32]); 6] = [
                ("self_attn.q_proj", &l.q_b),
                ("self_attn.k_proj", &l.k_b),
                ("self_attn.v_proj", &l.v_b),
                ("self_attn.out_proj", &l.o_b),
                ("fc1", &l.fc1_b),
                ("fc2", &l.fc2_b),
            ];
            for (name, values) in biases {
                shard.push(&format!("{b}.{name}.bias"), &[values.len()], values);
            }
        }
        for (name, w, bias) in [
            ("self_attn_layer_norm", &l.attn_norm_w, &l.attn_norm_b),
            ("final_layer_norm", &l.ffn_norm_w, &l.ffn_norm_b),
        ] {
            shard.push(&format!("{b}.{name}.weight"), &[h], w);
            shard.push(&format!("{b}.{name}.bias"), &[h], bias);
        }
    }
    shard.write(dir);
    model
}
