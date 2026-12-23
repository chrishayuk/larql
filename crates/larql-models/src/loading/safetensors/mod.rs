//! Model loading — safetensors, MLX, GGUF → ModelWeights.
//!
//! Handles dtype conversion (f16, bf16 → f32), HuggingFace cache resolution,
//! and architecture detection.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use ndarray::Array2;

use super::lm_head::{resolve_lm_head, LM_HEAD_KEY};
use crate::detect::{detect_architecture_validated, ModelError};
use crate::weights::{ModelWeights, PACKED_EXPERTS_DOWN_PROJ, PACKED_EXPERTS_GATE_UP_PROJ};

// ── H5b split ───────────────────────────────────────────────────────
// `safetensors.rs` carried four unrelated concerns in one file: shard
// walking + key normalisation (here), model-path resolution, MXFP4
// packed-expert expansion, and raw-dtype decoding. Each of the three
// below is a distinct format concern that shares only the shard loop.
mod dtype;
mod mxfp4;
mod paths;
mod shards;

pub(crate) use dtype::tensor_to_f32;
use mxfp4::{
    dequantize_per_expert_mxfp4, load_mxfp4_expert_tensors, MXFP4_BLOCKS_SUFFIX,
    MXFP4_SCALES_SUFFIX,
};
pub use paths::resolve_model_path;
use shards::{discover_shards, open_shards, Shard, ShardViews};

const SAFETENSORS_EXT: &str = "safetensors";
const GGUF_EXT: &str = "gguf";
const CONFIG_JSON: &str = "config.json";
const WEIGHTS_DIR: &str = "weights";
const MODEL_PREFIX: &str = "models--";
const SNAPSHOTS_DIR: &str = "snapshots";

/// `ModelWeights` holds matrices and vectors; a tensor of higher rank is
/// recorded in `skipped_tensors` unless the architecture keeps it packed.
const MAX_LOADED_RANK: usize = 2;

const MXFP4_ROUTER_WEIGHT: &str = "router.weight";

const BLOCK_SPARSE_ROUTER_WEIGHT: &str = "block_sparse_moe.gate.weight";
const MIXTRAL_GATE_PROJ: &str = "w1";
const MIXTRAL_DOWN_PROJ: &str = "w2";
const MIXTRAL_UP_PROJ: &str = "w3";

/// Returns true when `key` names a FFN weight tensor (gate/up/down projection
/// or packed expert block). Used by `load_model_dir_walk_only` to skip
/// decoding these entirely — critical for large models where decoding them
/// into f32 heap would blow RAM before they can be dropped.
pub fn is_ffn_tensor(key: &str) -> bool {
    crate::weights::FFN_TENSOR_PATTERNS
        .iter()
        .any(|p| key.contains(p))
}

/// Load model weights from a directory or file, never reading FFN tensors.
///
/// Equivalent to `load_model_dir` + `drop_ffn_weights` but without the heap
/// spike: FFN tensors are skipped at deserialisation time, so peak RSS
/// tracks only the retained (attention / embed / lm_head / norms) weights.
/// Use this with vindex-backed FFN (walk-only inference).
pub fn load_model_dir_walk_only(path: impl AsRef<Path>) -> Result<ModelWeights, ModelError> {
    load_model_dir_filtered(path, is_ffn_tensor)
}

/// Validated variant of [`load_model_dir_walk_only`].
pub fn load_model_dir_walk_only_validated(
    path: impl AsRef<Path>,
) -> Result<ModelWeights, ModelError> {
    load_model_dir_filtered_with_validation(path, is_ffn_tensor, true)
}

/// Load model weights from a directory or file.
///
/// Auto-detects the format:
/// - Directory with `.safetensors` files → safetensors loading
/// - Directory with `.gguf` file → GGUF loading (dequantized to f32)
/// - Single `.gguf` file → GGUF loading
///
/// Detects architecture from config.json (safetensors) or GGUF metadata.
pub fn load_model_dir(path: impl AsRef<Path>) -> Result<ModelWeights, ModelError> {
    load_model_dir_filtered(path, |_| false)
}

/// Validated variant of [`load_model_dir`].
///
/// Architecture detection stays permissive in `load_model_dir`; use this when
/// inference or extraction should fail fast on inconsistent config values.
pub fn load_model_dir_validated(path: impl AsRef<Path>) -> Result<ModelWeights, ModelError> {
    load_model_dir_filtered_with_validation(path, |_| false, true)
}

/// Same as `load_model_dir` but `skip_key` returning true causes a tensor to
/// be dropped before decode — its bytes are never read from the mmap and no
/// f32 heap allocation occurs for it.
pub fn load_model_dir_filtered(
    path: impl AsRef<Path>,
    skip_key: impl Fn(&str) -> bool,
) -> Result<ModelWeights, ModelError> {
    load_model_dir_filtered_with_validation(path, skip_key, false)
}

/// Validated variant of [`load_model_dir_filtered`].
pub fn load_model_dir_filtered_validated(
    path: impl AsRef<Path>,
    skip_key: impl Fn(&str) -> bool,
) -> Result<ModelWeights, ModelError> {
    load_model_dir_filtered_with_validation(path, skip_key, true)
}

fn load_model_dir_filtered_with_validation(
    path: impl AsRef<Path>,
    skip_key: impl Fn(&str) -> bool,
    validate_config: bool,
) -> Result<ModelWeights, ModelError> {
    let path = path.as_ref();

    // Single GGUF file
    if path.is_file() {
        if path.extension().is_some_and(|ext| ext == GGUF_EXT) {
            return super::gguf::load_gguf_filtered_with_validation(
                path,
                &skip_key,
                validate_config,
            );
        }
        return Err(ModelError::NotADirectory(path.to_path_buf()));
    }

    if !path.is_dir() {
        return Err(ModelError::NotADirectory(path.to_path_buf()));
    }

    // Check for GGUF files in directory
    let gguf_files: Vec<PathBuf> = std::fs::read_dir(path)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|ext| ext == GGUF_EXT))
        .collect();

    if !gguf_files.is_empty() {
        // Use the first (or largest) GGUF file
        let gguf_path = gguf_files
            .into_iter()
            .max_by_key(|p| std::fs::metadata(p).map(|m| m.len()).unwrap_or(0))
            .unwrap();
        return super::gguf::load_gguf_filtered_with_validation(
            &gguf_path,
            &skip_key,
            validate_config,
        );
    }

    // Safetensors loading (also handles MLX format — same files, sometimes in weights/ subdir)
    let arch = if validate_config {
        detect_architecture_validated(path)?
    } else {
        crate::detect_architecture(path)?
    };
    let prefixes = arch.key_prefixes_to_strip();

    let shards = open_shards(discover_shards(path)?)?;

    let mut tensors: HashMap<String, crate::WeightArray> = HashMap::new();
    let mut vectors: HashMap<String, Vec<f32>> = HashMap::new();
    let raw_bytes: HashMap<String, Vec<u8>> = HashMap::new();
    let mut packed_mmaps: HashMap<String, memmap2::Mmap> = HashMap::new();
    let mut packed_byte_ranges: HashMap<String, (String, usize, usize)> = HashMap::new();
    let mut skipped_tensors: Vec<(String, String)> = Vec::new();

    let expert_format = arch.expert_format();
    let is_packed_mxfp4 = expert_format == crate::ExpertFormat::PackedMxfp4;
    let is_packed_bf16 = expert_format == crate::ExpertFormat::PackedBF16;

    // Keys that must be preserved as raw bytes rather than converted to f32.
    // For PackedBF16: the expert operands are 3-D tensors
    // `[num_experts, out_dim, in_dim]` in BF16. Converting them to f32 would
    // double their footprint; the compute path dequantises per expert on demand.
    //
    // **The architecture names them; a substring rule does not.** Gemma 4
    // calls them `experts.{gate_up,down}_proj` while GraniteMoE calls them
    // `block_sparse_moe.{input,output}_linear.weight`, so matching on Gemma's
    // spelling silently excluded Granite — and an excluded 3-D tensor is not
    // an error, it is recorded in `skipped_tensors` below and *dropped*,
    // leaving a model that loads with no experts. Asking
    // `packed_experts_*_key` makes the arch the authority, the same way the
    // readers already resolve them.
    //
    // The substring test is retained as a union member, not a fallback: it can
    // only widen what is kept raw, and it keeps any packed family whose keys
    // are not yet arch-declared working exactly as before.
    let packed_expert_keys: HashSet<String> = if is_packed_bf16 {
        (0..arch.config().num_layers)
            .flat_map(|l| {
                [
                    arch.packed_experts_gate_up_key(l),
                    arch.packed_experts_down_key(l),
                ]
            })
            .flatten()
            .collect()
    } else {
        HashSet::new()
    };
    let should_keep_raw = |key: &str| -> bool {
        is_packed_bf16
            && (packed_expert_keys.contains(key)
                || key.contains(PACKED_EXPERTS_GATE_UP_PROJ)
                || key.contains(PACKED_EXPERTS_DOWN_PROJ))
    };

    let views = ShardViews::new(shards.iter().map(|shard| &shard.mmap[..]))?;

    // Quantised experts first: each is assembled from several tensors, which
    // may be spread over the shards, and the loop below skips what they used.
    let consumed = if is_packed_mxfp4 {
        // GPT-OSS: packed expert blocks+scales into per-expert tensors.
        load_mxfp4_expert_tensors(&views, prefixes, &skip_key, &mut tensors)?;
        views
            .names()
            .into_iter()
            .filter(|n| n.ends_with(MXFP4_BLOCKS_SUFFIX) || n.ends_with(MXFP4_SCALES_SUFFIX))
            .map(str::to_string)
            .collect()
    } else {
        // DeepSeek-V4: a separate (.weight=I8, .scale=F8_E8M0) pair per expert
        // projection. No-op for every other layout.
        dequantize_per_expert_mxfp4(&views, prefixes, &skip_key, &mut tensors)?
    };

    let mut retained: HashSet<usize> = HashSet::new();
    let mut unloaded_ranks: Vec<String> = Vec::new();
    for (index, shard) in shards.iter().enumerate() {
        let (header_len, metadata) = safetensors::SafeTensors::read_metadata(&shard.mmap)
            .map_err(|e| ModelError::Parse(e.to_string()))?;
        let data_base = header_len
            .checked_add(8)
            .ok_or_else(|| ModelError::Parse("safetensors data offset overflow".to_string()))?;

        for (name, view) in views.shard(index).tensors() {
            let key = normalize_key(&name, prefixes);
            if skip_key(&key) || consumed.contains(&name) {
                continue;
            }

            // PackedBF16 expert tensors: preserve mmap byte ranges,
            // skip f32 conversion, and avoid cloning multi-GB tensors.
            if should_keep_raw(&key) {
                let info = metadata.info(&name).ok_or_else(|| {
                    ModelError::Parse(format!("missing safetensors metadata for {name}"))
                })?;
                let offset = data_base.checked_add(info.data_offsets.0).ok_or_else(|| {
                    ModelError::Parse(format!("tensor {name}: data offset overflow"))
                })?;
                let length = info
                    .data_offsets
                    .1
                    .checked_sub(info.data_offsets.0)
                    .ok_or_else(|| {
                        ModelError::Parse(format!("tensor {name}: invalid data offsets"))
                    })?;
                packed_byte_ranges.insert(key, (shard_key(shard), offset, length));
                retained.insert(index);
                continue;
            }

            let shape = view.shape();
            if shape.len() > MAX_LOADED_RANK {
                skipped_tensors.push((key, format!("{:?} rank {}", view.dtype(), shape.len())));
                unloaded_ranks.push(name);
                continue;
            }
            let data = match tensor_to_f32(&view) {
                Ok(d) => d,
                Err(ModelError::UnsupportedDtype(dtype)) => {
                    skipped_tensors.push((key, dtype));
                    continue;
                }
                Err(ModelError::Parse(reason)) => {
                    return Err(ModelError::Parse(format!("tensor {name}: {reason}")))
                }
                Err(e) => return Err(e),
            };
            if let &[rows, columns] = shape {
                let arr = Array2::from_shape_vec((rows, columns), data)
                    .map_err(|e| ModelError::Parse(e.to_string()))?;
                tensors.insert(key, arr.into_shared());
            } else {
                // 0D scalar tensors (e.g., layer_scalar) are 1-element vectors.
                vectors.insert(key, data);
            }
        }
    }
    drop(views);
    packed_mmaps.extend(
        shards
            .into_iter()
            .enumerate()
            .filter(|(index, _)| retained.contains(index))
            .map(|(_, shard)| (shard_key(&shard), shard.mmap)),
    );
    if let Some(first) = unloaded_ranks.first() {
        // Vision towers and convolutions arrive here on every multimodal
        // checkpoint, so this is a notice and not a refusal.
        eprintln!(
            "note: {} tensor(s) with more than {MAX_LOADED_RANK} dimensions were not loaded \
             (first: {first})",
            unloaded_ranks.len()
        );
    }

    let embed_key = arch.embed_key();
    let embed = tensors
        .get(embed_key)
        .ok_or_else(|| ModelError::MissingTensor(embed_key.into()))?
        .clone();

    let lm_head = resolve_lm_head(tensors.get(LM_HEAD_KEY), &embed, arch.as_ref())?;
    let position_embed = arch
        .position_embed_key()
        .and_then(|key| tensors.get(key).cloned());

    let vocab_size = lm_head.shape()[0];
    let cfg = arch.config();

    let weights = ModelWeights {
        tensors,
        vectors,
        raw_bytes,
        skipped_tensors,
        packed_mmaps,
        packed_byte_ranges,
        per_layer_ffn_format: Default::default(),
        per_layer_ffn_arrangement: Default::default(),
        embed,
        lm_head,
        position_embed,
        num_layers: cfg.num_layers,
        hidden_size: cfg.hidden_size,
        intermediate_size: cfg.intermediate_size,
        vocab_size,
        head_dim: cfg.head_dim,
        num_q_heads: cfg.num_q_heads,
        num_kv_heads: cfg.num_kv_heads,
        rope_base: cfg.rope_base,
        arch,
    };
    weights.require_declared_norms(&skip_key)?;
    Ok(weights)
}

/// How `packed_byte_ranges` names the shard a range lives in.
fn shard_key(shard: &Shard) -> String {
    shard.path.to_string_lossy().into_owned()
}

pub(crate) fn normalize_key(key: &str, prefixes: &[&str]) -> String {
    for prefix in prefixes {
        if let Some(stripped) = key.strip_prefix(prefix) {
            return stripped.to_string();
        }
    }
    key.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    // Tests that mutate HOME must not run concurrently.

    // ── is_ffn_tensor ──────────────────────────────────────────────────────

    #[test]
    fn is_ffn_tensor_gate_proj() {
        assert!(is_ffn_tensor("layers.0.mlp.gate_proj.weight"));
        assert!(is_ffn_tensor("layers.31.mlp.up_proj.weight"));
        assert!(is_ffn_tensor("layers.0.mlp.down_proj.weight"));
    }

    #[test]
    fn is_ffn_tensor_ffn_variants() {
        assert!(is_ffn_tensor("layers.0.ffn_gate"));
        assert!(is_ffn_tensor("layers.0.ffn_up"));
        assert!(is_ffn_tensor("layers.0.ffn_down"));
    }

    #[test]
    fn is_ffn_tensor_moe_experts() {
        assert!(is_ffn_tensor("layers.0.mlp.experts.0.gate_proj.weight"));
        assert!(is_ffn_tensor(
            "layers.0.block_sparse_moe.experts.1.w1.weight"
        ));
    }

    #[test]
    fn is_ffn_tensor_packed_keys() {
        assert!(is_ffn_tensor("packed_gate_up_blocks"));
        assert!(is_ffn_tensor("packed_down_blocks"));
    }

    #[test]
    fn is_ffn_tensor_rejects_non_ffn() {
        assert!(!is_ffn_tensor("layers.0.self_attn.q_proj.weight"));
        assert!(!is_ffn_tensor("layers.0.input_layernorm.weight"));
        assert!(!is_ffn_tensor("embed_tokens.weight"));
        assert!(!is_ffn_tensor("norm.weight"));
        assert!(!is_ffn_tensor("lm_head.weight"));
    }

    #[test]
    fn is_ffn_tensor_empty_key() {
        assert!(!is_ffn_tensor(""));
    }

    // ── normalize_key ──────────────────────────────────────────────────────

    #[test]
    fn normalize_key_strips_first_matching_prefix() {
        let prefixes = &["model.language_model.", "model."];
        // Longer prefix matches first
        assert_eq!(
            normalize_key(
                "model.language_model.layers.0.mlp.gate_proj.weight",
                prefixes
            ),
            "layers.0.mlp.gate_proj.weight"
        );
    }

    #[test]
    fn normalize_key_falls_through_to_shorter_prefix() {
        let prefixes = &["model.language_model.", "model."];
        assert_eq!(normalize_key("model.norm.weight", prefixes), "norm.weight");
    }

    #[test]
    fn normalize_key_no_match_passthrough() {
        let prefixes = &["model."];
        assert_eq!(
            normalize_key("embed_tokens.weight", prefixes),
            "embed_tokens.weight"
        );
    }

    #[test]
    fn normalize_key_empty_prefixes() {
        assert_eq!(normalize_key("layers.0.weight", &[]), "layers.0.weight");
    }

    // ── resolve_model_path ─────────────────────────────────────────────────

    // ── FP8 decoders (per-byte bit-pattern → f32) ─────────────────────────

    // ── tensor_to_f32 dispatcher ──────────────────────────────────────────

    // ── the six public entry points ─────────────────────────────────────
    //
    // All delegate to `load_model_dir_filtered_with_validation`, and none
    // was exercised: the loader family was reachable only through a real
    // model directory, so the split left every wrapper uncovered. The
    // `NotADirectory` contract is the one branch testable without weights,
    // and it pins that each wrapper actually forwards rather than
    // shadowing the check.

    fn missing_path() -> std::path::PathBuf {
        std::path::PathBuf::from("/nonexistent/larql/model/dir")
    }

    /// `ModelWeights` has no `Debug`, so `unwrap_err()` is unavailable —
    /// reduce the `Result` to a bool first. Written as `matches!` rather
    /// than match arms with `panic!` bodies so the helper adds no branches
    /// that only execute when a test fails.
    fn assert_not_a_directory(res: Result<ModelWeights, ModelError>, which: &str) {
        assert!(
            matches!(res, Err(ModelError::NotADirectory(_))),
            "{which} should report NotADirectory"
        );
    }

    #[test]
    fn every_loader_entry_point_rejects_a_missing_path() {
        assert_not_a_directory(load_model_dir(missing_path()), "load_model_dir");
        assert_not_a_directory(
            load_model_dir_validated(missing_path()),
            "load_model_dir_validated",
        );
        assert_not_a_directory(
            load_model_dir_walk_only(missing_path()),
            "load_model_dir_walk_only",
        );
        assert_not_a_directory(
            load_model_dir_walk_only_validated(missing_path()),
            "load_model_dir_walk_only_validated",
        );
        assert_not_a_directory(
            load_model_dir_filtered(missing_path(), |_| false),
            "load_model_dir_filtered",
        );
        assert_not_a_directory(
            load_model_dir_filtered_validated(missing_path(), |_| false),
            "load_model_dir_filtered_validated",
        );
    }

    #[test]
    fn a_plain_file_that_is_not_gguf_is_not_a_directory() {
        // The `path.is_file()` branch: only a `.gguf` file is a valid
        // single-file model; anything else falls through to the same error
        // a missing directory produces.
        let tmp = tempfile::tempdir().unwrap();
        let f = tmp.path().join("weights.bin");
        std::fs::write(&f, b"not a model").unwrap();
        assert_not_a_directory(load_model_dir(&f), "plain file");
    }

    #[test]
    fn a_directory_with_no_config_fails_architecture_detection_not_the_path_check() {
        // Distinguishes the two early failures: an empty *directory* gets
        // past `is_dir` and dies in detection, so a NotADirectory here
        // would mean the path check was wrong.
        let tmp = tempfile::tempdir().unwrap();
        let res = load_model_dir(tmp.path());
        assert!(
            !matches!(res, Err(ModelError::NotADirectory(_))),
            "an existing empty dir must fail architecture detection, not the \
             path check"
        );
        assert!(res.is_err(), "an empty directory is not a loadable model");
    }
}
