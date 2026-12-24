//! One small model, written as safetensors and as its GGUF conversion.

use std::path::{Path, PathBuf};

use larql_models::loading::gguf::{GgufTensor, GgufValue, GgufWriter};
use larql_models::quant::ggml::TYPE_F32;

pub(super) const HIDDEN: usize = 16;
pub(super) const HEADS: usize = 4;
/// Fewer than `HEADS`, so grouping K rows by the wrong count shows.
pub(super) const KV_HEADS: usize = 2;
pub(super) const HEAD_DIM: usize = 6;
pub(super) const FFN: usize = 20;
pub(super) const VOCAB: usize = 32;
const ROPE_THETA: f64 = 500_000.0;
/// Fine enough to tell every element of the model apart, and exact in f32
/// before and after a norm offset of one.
const STEP: f32 = 1.0 / 64.0;

const OUTPUT_HEAD: &str = "lm_head.weight";

pub(super) const TOKENIZER: &str =
    r#"{"version":"1.0","model":{"type":"BPE","vocab":{},"merges":[]},"added_tokens":[]}"#;

/// What llama.cpp's converter does to a tensor's values.
#[derive(Clone, Copy)]
pub(super) enum Conversion {
    Unchanged,
    /// `reshape(heads, 2, pairs).swapaxes(1, 2)` over the rows.
    InterleavedRows(usize),
    /// A constant added to a norm.
    Plus(f32),
}

pub(super) struct Tensor {
    /// The architecture's key, which is the HF name without its prefix.
    pub(super) key: String,
    gguf_name: String,
    /// `[rows, columns]` or `[len]`, as the HF checkpoint stores it.
    pub(super) shape: Vec<usize>,
    pub(super) values: Vec<f32>,
    conversion: Conversion,
}

impl Tensor {
    fn converted(&self) -> Vec<f32> {
        match self.conversion {
            Conversion::Unchanged => self.values.clone(),
            Conversion::Plus(offset) => self.values.iter().map(|v| v + offset).collect(),
            Conversion::InterleavedRows(heads) => {
                let (rows, columns) = (self.shape[0], self.shape[1]);
                let pairs = rows / heads / 2;
                let mut out = Vec::with_capacity(self.values.len());
                for head in 0..heads {
                    for pair in 0..pairs {
                        for half in 0..2 {
                            let row = head * 2 * pairs + half * pairs + pair;
                            out.extend(&self.values[row * columns..(row + 1) * columns]);
                        }
                    }
                }
                out
            }
        }
    }
}

pub(super) struct Model {
    gguf_architecture: &'static str,
    config: serde_json::Value,
    tensors: Vec<Tensor>,
    /// Written to the GGUF only, as `(name, dims, values)`.
    gguf_only: Vec<(String, Vec<u64>, Vec<f32>)>,
    /// Write every GGUF matrix with its two axes swapped, but the output head,
    /// which no reader re-orients.
    pub(super) transposed: bool,
}

impl Model {
    fn new(model_type: &str, gguf_architecture: &'static str, extra: serde_json::Value) -> Self {
        let mut config = serde_json::json!({
            "model_type": model_type,
            "hidden_size": HIDDEN,
            "num_hidden_layers": 1,
            "intermediate_size": FFN,
            "num_attention_heads": HEADS,
            "num_key_value_heads": KV_HEADS,
            "head_dim": HEAD_DIM,
            "vocab_size": VOCAB,
            "rope_theta": ROPE_THETA,
        });
        let extra = extra.as_object().unwrap().clone();
        config.as_object_mut().unwrap().extend(extra);
        let arch = larql_models::detect_from_json(&config);
        let mut model = Self {
            gguf_architecture,
            config,
            tensors: Vec::new(),
            gguf_only: Vec::new(),
            transposed: false,
        };
        let (query, key_value) = (HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM);
        for (key, name, shape) in [
            (arch.embed_key().into(), "token_embd", [VOCAB, HIDDEN]),
            (arch.attn_v_key(0), "blk.0.attn_v", [key_value, HIDDEN]),
            (arch.attn_o_key(0), "blk.0.attn_output", [HIDDEN, query]),
            (arch.ffn_gate_key(0), "blk.0.ffn_gate", [FFN, HIDDEN]),
            (arch.ffn_up_key(0), "blk.0.ffn_up", [FFN, HIDDEN]),
            (arch.ffn_down_key(0), "blk.0.ffn_down", [HIDDEN, FFN]),
        ] {
            model.add(key, name, &shape, Conversion::Unchanged);
        }
        model
    }

    fn add(&mut self, key: String, gguf_name: &str, shape: &[usize], conversion: Conversion) {
        let first = self.tensors.iter().map(|t| t.values.len()).sum::<usize>();
        let count = shape.iter().product::<usize>();
        self.tensors.push(Tensor {
            key,
            gguf_name: format!("{gguf_name}.weight"),
            shape: shape.to_vec(),
            values: (first..first + count).map(|i| i as f32 * STEP).collect(),
            conversion,
        });
    }

    /// Q and K rows interleaved per head, with unequal head counts, and the
    /// rotary scaling stated only by a frequency table.
    pub(super) fn llama() -> Self {
        let mut model = Self::new(
            "llama",
            "llama",
            serde_json::json!({"rope_scaling": {
                "rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0,
                "high_freq_factor": 4.0, "original_max_position_embeddings": 8192,
            }}),
        );
        let arch = larql_models::detect_from_json(&model.config);
        for (key, name, heads) in [
            (arch.attn_q_key(0), "blk.0.attn_q", HEADS),
            (arch.attn_k_key(0), "blk.0.attn_k", KV_HEADS),
        ] {
            let shape = [heads * HEAD_DIM, HIDDEN];
            model.add(key, name, &shape, Conversion::InterleavedRows(heads));
        }
        for (key, name) in [
            (arch.input_layernorm_key(0), "blk.0.attn_norm"),
            (arch.post_attention_layernorm_key(0), "blk.0.ffn_norm"),
            (arch.final_norm_key().to_string(), "output_norm"),
        ] {
            model.add(key, name, &[HIDDEN], Conversion::Unchanged);
        }
        let head = OUTPUT_HEAD.to_string();
        model.add(head, "output", &[VOCAB, HIDDEN], Conversion::Unchanged);
        // Llama 3's divisors at this theta: the first two pairs turn too fast
        // to be scaled and the last too slowly not to be.
        model.gguf_only(
            "rope_freqs.weight",
            &[HEAD_DIM as u64 / 2],
            &[1.0, 1.0, 8.0],
        );
        model
    }

    /// Four block norms and two QK norms stored with one added, under names
    /// the shared GGUF table maps to other norms. Q and K are not reordered.
    pub(super) fn gemma() -> Self {
        let mut model = Self::new("gemma3", "gemma3", serde_json::json!({}));
        let arch = larql_models::detect_from_json(&model.config);
        for (key, name, heads) in [
            (arch.attn_q_key(0), "blk.0.attn_q", HEADS),
            (arch.attn_k_key(0), "blk.0.attn_k", KV_HEADS),
        ] {
            let shape = [heads * HEAD_DIM, HIDDEN];
            model.add(key, name, &shape, Conversion::Unchanged);
        }
        let feedforward = |key: Option<String>| key.expect("this family has four block norms");
        for (key, name, len) in [
            (arch.input_layernorm_key(0), "attn_norm", HIDDEN),
            (
                arch.post_attention_layernorm_key(0),
                "post_attention_norm",
                HIDDEN,
            ),
            (
                feedforward(arch.pre_feedforward_layernorm_key(0)),
                "ffn_norm",
                HIDDEN,
            ),
            (
                feedforward(arch.post_feedforward_layernorm_key(0)),
                "post_ffw_norm",
                HIDDEN,
            ),
            (arch.attn_q_norm_key(0).unwrap(), "attn_q_norm", HEAD_DIM),
            (arch.attn_k_norm_key(0).unwrap(), "attn_k_norm", HEAD_DIM),
        ] {
            model.add(key, &format!("blk.0.{name}"), &[len], Conversion::Plus(1.0));
        }
        let key = arch.final_norm_key().to_string();
        model.add(key, "output_norm", &[HIDDEN], Conversion::Plus(1.0));
        model
    }

    pub(super) fn tensors(&self) -> &[Tensor] {
        &self.tensors
    }

    /// Add a tensor the safetensors checkpoint does not have.
    pub(super) fn gguf_only(&mut self, name: &str, dims: &[u64], values: &[f32]) {
        self.gguf_only
            .push((name.to_string(), dims.to_vec(), values.to_vec()));
    }

    pub(super) fn save_safetensors(&self, root: &Path) -> PathBuf {
        let dir = root.join("safetensors");
        std::fs::create_dir(&dir).unwrap();
        std::fs::write(dir.join("config.json"), self.config.to_string()).unwrap();
        std::fs::write(dir.join("tokenizer.json"), TOKENIZER).unwrap();
        let stored: Vec<(String, &Tensor, Vec<u8>)> = self
            .tensors
            .iter()
            .map(|tensor| {
                let name = match tensor.key.as_str() {
                    OUTPUT_HEAD => tensor.key.clone(),
                    key => format!("model.{key}"),
                };
                (name, tensor, bytes(&tensor.values))
            })
            .collect();
        let views = stored.iter().map(|(name, tensor, bytes)| {
            let dtype = safetensors::Dtype::F32;
            let view = safetensors::tensor::TensorView::new(dtype, tensor.shape.clone(), bytes);
            (name.clone(), view.unwrap())
        });
        let file = safetensors::tensor::serialize(views, None).unwrap();
        std::fs::write(dir.join("model.safetensors"), file).unwrap();
        dir
    }

    pub(super) fn save_gguf(&self, root: &Path) -> PathBuf {
        let dir = root.join("gguf");
        std::fs::create_dir(&dir).unwrap();
        std::fs::write(dir.join("tokenizer.json"), TOKENIZER).unwrap();
        let mut writer = GgufWriter::new();
        let architecture = self.gguf_architecture;
        writer.meta(
            "general.architecture",
            GgufValue::String(architecture.into()),
        );
        for (key, value) in [
            ("embedding_length", HIDDEN),
            ("block_count", 1),
            ("feed_forward_length", FFN),
            ("attention.head_count", HEADS),
            ("attention.head_count_kv", KV_HEADS),
            ("attention.key_length", HEAD_DIM),
            ("vocab_size", VOCAB),
        ] {
            let value = GgufValue::U32(value as u32);
            writer.meta(format!("{architecture}.{key}"), value);
        }
        let theta = GgufValue::F32(ROPE_THETA as f32);
        writer.meta(format!("{architecture}.rope.freq_base"), theta);

        for tensor in &self.tensors {
            let mut values = tensor.converted();
            // GGUF lists dimensions innermost first.
            let mut dims: Vec<u64> = tensor.shape.iter().rev().map(|&d| d as u64).collect();
            let swap = self.transposed && tensor.key != OUTPUT_HEAD;
            if let (true, &[rows, columns]) = (swap, tensor.shape.as_slice()) {
                dims.reverse();
                values = (0..columns)
                    .flat_map(|column| (0..rows).map(move |row| row * columns + column))
                    .map(|i| values[i])
                    .collect();
            }
            writer.tensor(f32_tensor(&tensor.gguf_name, dims, &values));
        }
        for (name, dims, values) in &self.gguf_only {
            writer.tensor(f32_tensor(name, dims.clone(), values));
        }
        let path = dir.join("model.gguf");
        writer.write_to_file(&path).unwrap();
        path
    }
}

fn f32_tensor(name: &str, dims: Vec<u64>, values: &[f32]) -> GgufTensor {
    GgufTensor {
        name: name.to_string(),
        dims,
        ggml_type: TYPE_F32,
        data: bytes(values),
    }
}

fn bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}
