//! A synthetic miniature speech model — the MOSS execution shape
//! (backbone + summed audio tables + depth transformer + per-codebook
//! heads) at toy dimensions, for exercising the generation machinery in
//! CI without a checkpoint.
//!
//! Follows the crate's [`crate::test_utils`] precedent: an always-compiled
//! support module so integration tests under `tests/` can use it. Every
//! dimension is read off the built weights or spelled as a named
//! constant here — nothing is tied to the release checkpoint.

use ndarray::Array2;

use larql_models::speech::moss_tts_realtime::{
    DepthTransformerModel, LocalTransformerConfig, MossTtsRealtimeConfig,
};
use larql_models::test_fixtures::make_test_weights;
use larql_models::ModelWeights;

/// Codebooks per frame in the synthetic model.
pub const SYNTH_RVQ: usize = 3;
/// Audio-side vocabulary per codebook, specials included.
pub const SYNTH_AUDIO_VOCAB: usize = 16;
/// The audio pad id; BOS and EOS are derived from it by
/// [`MossTtsRealtimeConfig`] exactly as on the real checkpoint.
pub const SYNTH_AUDIO_PAD: usize = 10;
/// The text id fed once the text stream is exhausted. Any in-vocabulary
/// id works; the value only has to be consistent across compared runs.
pub const SYNTH_TEXT_PAD: u32 = 1;

/// The full synthetic bundle, ready for a
/// [`crate::speech::moss_session::MossSpeech`] borrow.
pub struct SynthSpeechModel {
    pub backbone: ModelWeights,
    pub depth: DepthTransformerModel,
    pub audio_tables: Vec<Array2<f32>>,
    pub config: MossTtsRealtimeConfig,
}

/// Deterministic filler: the same LCG family the crate's other synthetic
/// fixtures use, seeded per tensor so tables differ from each other.
fn filled(rows: usize, cols: usize, seed: u64, scale: f32) -> Array2<f32> {
    let mut state = seed;
    Array2::from_shape_fn((rows, cols), |_| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 32) as u32 as f32 / u32::MAX as f32 * 2.0 * scale - scale
    })
}

/// Build the synthetic speech model. Deterministic: two calls produce
/// identical weights.
pub fn synth_speech_model() -> SynthSpeechModel {
    synth_speech_model_from(make_test_weights(), make_test_weights())
}

/// The synthetic speech model at dimensions that divide into Q4_K
/// super-blocks, so the Q4_K packers accept it (the default toy
/// dimensions are refused). Slower than [`synth_speech_model`]; use it
/// only where quantisation is the point.
pub fn synth_q4k_speech_model() -> SynthSpeechModel {
    synth_speech_model_from(
        q4k_divisible_weights(Q4K_BACKBONE_SEED),
        q4k_divisible_weights(Q4K_DEPTH_SEED),
    )
}

/// Hidden, intermediate and attention widths of the Q4_K-divisible
/// variant: one Q4_K super-block (256 elements) each.
const Q4K_WIDTH: usize = 256;
const Q4K_HEAD_DIM: usize = 64;
const Q4K_NUM_Q_HEADS: usize = Q4K_WIDTH / Q4K_HEAD_DIM;
const Q4K_NUM_KV_HEADS: usize = 2;
const Q4K_VOCAB: usize = 32;
const Q4K_BACKBONE_SEED: u64 = 0x4000;
const Q4K_DEPTH_SEED: u64 = 0x5000;
/// Weight magnitude: small enough that activations stay tame.
const Q4K_WEIGHT_SCALE: f32 = 0.05;

/// A one-layer gated-SiLU model whose every projection is Q4_K-packable.
fn q4k_divisible_weights(seed: u64) -> ModelWeights {
    use std::collections::HashMap;

    let arch = larql_models::detect_from_json(&serde_json::json!({
        "model_type": "tinymodel",
        "hidden_size": Q4K_WIDTH,
        "num_hidden_layers": 1,
        "intermediate_size": Q4K_WIDTH,
        "head_dim": Q4K_HEAD_DIM,
        "num_attention_heads": Q4K_NUM_Q_HEADS,
        "num_key_value_heads": Q4K_NUM_KV_HEADS,
        "vocab_size": Q4K_VOCAB,
    }));
    let mut next_seed = seed;
    let mut mat = |rows: usize, cols: usize| {
        next_seed += 1;
        filled(rows, cols, next_seed, Q4K_WEIGHT_SCALE).into_shared()
    };
    let q_dim = Q4K_NUM_Q_HEADS * Q4K_HEAD_DIM;
    let kv_dim = Q4K_NUM_KV_HEADS * Q4K_HEAD_DIM;
    let mut tensors = HashMap::new();
    tensors.insert(arch.attn_q_key(0), mat(q_dim, Q4K_WIDTH));
    tensors.insert(arch.attn_k_key(0), mat(kv_dim, Q4K_WIDTH));
    tensors.insert(arch.attn_v_key(0), mat(kv_dim, Q4K_WIDTH));
    tensors.insert(arch.attn_o_key(0), mat(Q4K_WIDTH, q_dim));
    tensors.insert(arch.ffn_gate_key(0), mat(Q4K_WIDTH, Q4K_WIDTH));
    tensors.insert(arch.ffn_up_key(0), mat(Q4K_WIDTH, Q4K_WIDTH));
    tensors.insert(arch.ffn_down_key(0), mat(Q4K_WIDTH, Q4K_WIDTH));
    let embed = mat(Q4K_VOCAB, Q4K_WIDTH);
    tensors.insert(arch.embed_key().to_string(), embed.clone());
    let mut vectors = HashMap::new();
    vectors.insert(arch.final_norm_key().to_string(), vec![1.0; Q4K_WIDTH]);
    vectors.insert(arch.input_layernorm_key(0), vec![1.0; Q4K_WIDTH]);
    vectors.insert(arch.post_attention_layernorm_key(0), vec![1.0; Q4K_WIDTH]);
    ModelWeights {
        tensors,
        vectors,
        raw_bytes: HashMap::new(),
        packed_mmaps: HashMap::new(),
        skipped_tensors: Vec::new(),
        packed_byte_ranges: HashMap::new(),
        per_layer_ffn_format: Default::default(),
        per_layer_ffn_arrangement: Default::default(),
        lm_head: mat(Q4K_VOCAB, Q4K_WIDTH),
        embed,
        position_embed: None,
        arch,
        num_layers: 1,
        hidden_size: Q4K_WIDTH,
        intermediate_size: Q4K_WIDTH,
        vocab_size: Q4K_VOCAB,
        head_dim: Q4K_HEAD_DIM,
        num_q_heads: Q4K_NUM_Q_HEADS,
        num_kv_heads: Q4K_NUM_KV_HEADS,
        rope_base: 10_000.0,
    }
}

/// The speech bundle around a given backbone and depth transformer.
fn synth_speech_model_from(
    backbone: ModelWeights,
    depth_weights: ModelWeights,
) -> SynthSpeechModel {
    let hidden = backbone.hidden_size;
    assert_eq!(
        depth_weights.hidden_size, hidden,
        "depth hidden size must match the backbone (no projection exists between them)"
    );

    let audio_tables: Vec<Array2<f32>> = (0..SYNTH_RVQ)
        .map(|table| filled(SYNTH_AUDIO_VOCAB, hidden, 0x1000 + table as u64, 0.05))
        .collect();
    let embed_tables: Vec<Array2<f32>> = (0..SYNTH_RVQ - 1)
        .map(|table| filled(SYNTH_AUDIO_VOCAB, hidden, 0x2000 + table as u64, 0.05))
        .collect();
    let lm_heads: Vec<Array2<f32>> = (0..SYNTH_RVQ)
        .map(|head| filled(SYNTH_AUDIO_VOCAB, hidden, 0x3000 + head as u64, 0.5))
        .collect();

    let local = LocalTransformerConfig {
        hidden_size: hidden,
        num_layers: depth_weights.num_layers,
        num_q_heads: depth_weights.num_q_heads,
        num_kv_heads: depth_weights.num_kv_heads,
        head_dim: depth_weights.head_dim,
        intermediate_size: depth_weights.intermediate_size,
        norm_eps: 1e-6,
        rope_base: depth_weights.rope_base,
        max_position_embeddings: SYNTH_RVQ + 1,
    };
    let config = MossTtsRealtimeConfig {
        rvq: SYNTH_RVQ,
        audio_vocab_size: SYNTH_AUDIO_VOCAB,
        audio_pad_token: SYNTH_AUDIO_PAD,
        local,
    };

    SynthSpeechModel {
        backbone,
        depth: DepthTransformerModel {
            weights: depth_weights,
            embed_tables,
            lm_heads,
        },
        audio_tables,
        config,
    }
}

/// A turn matrix at the synthetic model's shape: `rows` text ids on
/// column 0, every audio channel at pad — the structural minimum the
/// prompt contract requires.
pub fn synth_turn_matrix(rows: usize, config: &MossTtsRealtimeConfig) -> Array2<u32> {
    let mut matrix =
        Array2::<u32>::from_elem((rows, 1 + config.rvq), config.audio_pad_token as u32);
    for row in 0..rows {
        matrix[[row, 0]] = (row % 8) as u32;
    }
    matrix
}

/// A word-level tokenizer carrying the MOSS protocol specials
/// (`<|audio_pad|>`, `<|text_pad|>`) as added tokens — enough for the
/// prompt builder's structural contract (splice rows, lead placement,
/// single-id specials) to be exercised without the release tokenizer.
/// Unknown words collapse to `[UNK]`, which the prompt structure does
/// not care about.
pub fn synth_moss_tokenizer() -> tokenizers::Tokenizer {
    let words = ["hello", "world", "one", "two", "three", "four", "five"];
    let mut vocab = serde_json::Map::new();
    for (id, word) in words.iter().enumerate() {
        vocab.insert((*word).to_string(), serde_json::Value::Number(id.into()));
    }
    let unk_id = words.len() as u64;
    vocab.insert("[UNK]".into(), serde_json::Value::Number(unk_id.into()));
    let specials = ["<|audio_pad|>", "<|text_pad|>"];
    let added_tokens: Vec<serde_json::Value> = specials
        .iter()
        .enumerate()
        .map(|(offset, content)| {
            serde_json::json!({
                "id": unk_id + 1 + offset as u64,
                "content": content,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true,
            })
        })
        .collect();
    let tokenizer_json = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added_tokens,
        "normalizer": null,
        "pre_tokenizer": { "type": "Whitespace" },
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": vocab,
            "unk_token": "[UNK]"
        }
    });
    let bytes = serde_json::to_vec(&tokenizer_json).expect("tokenizer json");
    tokenizers::Tokenizer::from_bytes(&bytes).expect("synthetic moss tokenizer")
}
