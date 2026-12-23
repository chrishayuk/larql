//! Q4_K weight loader — reconstructs the minimum `ModelWeights` needed
//! to drive a Q4_K vindex forward pass: embeddings, norms, optional
//! `lm_head`, and packed-byte-range references for `attn_weights_q4k.bin`,
//! `interleaved_kquant.bin`, and the per-layer `layers/layer_{L:02}.weights`
//! files. The forward pass dequantises on demand.

use std::collections::HashMap;
use std::path::Path;

use larql_models::ModelWeights;

use crate::error::VindexError;
use crate::format::filenames::*;
use crate::format::kquant_rows::dequantize_matrix;
use crate::format::load::load_vindex_config;
use crate::index::core::IndexLoadCallbacks;

use super::super::write_f32::{kind, WeightEntry};
use super::{entry, expert_in_shard, lm_head};

/// Expert-shard variant of [`super::load_model_weights_kquant`].
///
/// Identical to the full loader except that when `expert_filter` is `Some((start,
/// end_excl))`, per-layer expert entries outside `[start, end_excl)` are not
/// inserted into `packed_byte_ranges`. Only the owned experts' byte-range
/// records are kept; the mmap of each layer file still covers the whole file
/// (the OS pages for unowned experts simply stay unpopulated).
///
/// A mini-process launched with `--experts 0-15` sets
/// `expert_filter = Some((0, 16))` and loads only experts 0–15, reducing
/// steady-state RSS from ~15 GB (all 128 experts) to ~120 MB (16 experts × 30
/// layers × 4 MB each).
pub fn load_model_weights_kquant_shard(
    dir: &Path,
    callbacks: &mut dyn IndexLoadCallbacks,
    expert_filter: Option<(usize, usize)>,
) -> Result<ModelWeights, VindexError> {
    let config = load_vindex_config(dir)?;

    if !config.has_model_weights {
        return Err(VindexError::Parse(
            "vindex does not contain model weights. Rebuild with --level all --quant q4k".into(),
        ));
    }
    if config.quant != crate::QuantFormat::Q4K {
        return Err(VindexError::Parse(format!(
            "load_model_weights_kquant expects a Q4_K vindex, got quant={}",
            config.quant,
        )));
    }

    let model_cfg = config
        .model_config
        .as_ref()
        .ok_or_else(|| VindexError::Parse("vindex missing model_config in index.json".into()))?;

    // Reconstruct architecture (shared with the f32 loader — see
    // `super::arch::build_arch_json`).
    let arch_obj = super::arch::build_arch_json(&config, model_cfg);
    let arch = larql_models::detect_from_json(&arch_obj);

    // Embeddings — required for token lookup at layer 0. The Q4_K
    // loader always loads them; only the f32 path has a `skip_embed`
    // option for FFN-service workers.
    let embed = super::embeddings::load_embeddings(dir, &config, callbacks)?;

    // norms.bin (f32) — loaded via weight_manifest.json, filtered to vector entries.
    let manifest_path = dir.join(WEIGHT_MANIFEST_JSON);
    let mut vectors: HashMap<String, Vec<f32>> = HashMap::new();
    let mut tensors: HashMap<String, larql_models::WeightArray> = HashMap::new();
    let mut packed_mmaps: HashMap<String, memmap2::Mmap> = HashMap::new();
    let mut packed_byte_ranges: HashMap<String, (String, usize, usize)> = HashMap::new();
    let mut per_layer_ffn_format: HashMap<usize, String> = HashMap::new();
    let mut per_layer_ffn_arrangement: HashMap<
        usize,
        larql_models::weights::PerLayerFfnArrangement,
    > = HashMap::new();

    if manifest_path.exists() {
        let manifest_text = std::fs::read_to_string(&manifest_path)?;
        let entries: Vec<WeightEntry> =
            serde_json::from_str(&manifest_text).map_err(|e| VindexError::Parse(e.to_string()))?;

        let mut files = entry::EntryFiles::new(dir, config.extract_level);
        for entry in &entries {
            if entry.file.is_empty() {
                continue;
            }
            if entry.kind != kind::VECTOR
                && entry.kind != kind::TENSOR_Q4K
                && entry.kind != kind::TENSOR_F16
                && entry.kind != kind::PACKED_BF16
            {
                continue;
            }

            let Some(raw_bytes) = files.bytes(entry, &entry.file)? else {
                continue;
            };

            if entry.kind == kind::PACKED_BF16 {
                // Record the byte range into the mmap — do NOT clone (could be 43 GB).
                // The mmap stays alive in packed_mmaps; get_packed_bytes() returns the slice.
                // `bytes` proved that both fields fit this host.
                packed_byte_ranges.insert(
                    entry.key.clone(),
                    (entry.file.clone(), entry.offset as usize, raw_bytes.len()),
                );
            } else if entry.kind == kind::VECTOR {
                vectors.insert(entry.key.clone(), entry::floats(entry, raw_bytes)?);
            } else {
                // tensor_q4k / tensor_f16: 2D tensor (PLE weights for Gemma 4
                // E2B). Decode to f32 and insert into weights.tensors so
                // `ple.rs` can look it up like any other dense matrix.
                let values = if entry.kind == kind::TENSOR_Q4K {
                    let (rows, cols) = entry::matrix_shape(entry)?;
                    let format = crate::quant::registry::lookup("Q4_K").ok_or_else(|| {
                        VindexError::Parse("Q4_K is not a registered k-quant format".into())
                    })?;
                    dequantize_matrix(format, raw_bytes, rows, cols)
                        .map_err(|e| VindexError::Parse(format!("`{}`: {e}", entry.key)))?
                } else {
                    entry::floats(entry, raw_bytes)?
                };
                tensors.insert(entry.key.clone(), entry::matrix(entry, values)?);
            }
        }
        // Move packed file mmaps into the outer map so they outlive this block.
        for (filename, mmap) in files.into_maps() {
            if packed_byte_ranges.values().any(|(f, _, _)| f == &filename) {
                packed_mmaps.insert(filename, mmap);
            }
        }
    }

    // ── Per-layer FFN weights: layers/layer_{L:02}.weights (§5.12) ──────────
    // Loaded when index.json carries `ffn_layout: "per_layer"`. For each
    // layer file: mmap it, parse the header + offset table, record per-entry
    // byte ranges keyed as `"layers/{layer}/{entry}/gate_up"` and `"layers/{layer}/{entry}/down"`.
    if config.ffn_layout == Some(crate::config::FfnLayout::PerLayer) {
        use super::super::write_layers::parse_layer_weights_header;
        use crate::format::filenames::layer_weights_filename;
        for l in 0..config.num_layers {
            let filename = layer_weights_filename(l);
            let fpath = dir.join(&filename);
            if !fpath.exists() {
                continue;
            }
            let unreadable = |why: String| VindexError::Parse(format!("{filename}: {why}"));
            let store = std::fs::File::open(&fpath).map_err(|e| unreadable(e.to_string()))?;
            // The file is there, so its layer is stored here. Skipping one that
            // does not parse would run the layer without its experts.
            let mmap = super::map_if_nonempty(&store)?
                .ok_or_else(|| unreadable("the layer store is empty".into()))?;
            let header = parse_layer_weights_header(&mmap).ok_or_else(|| {
                unreadable("not a readable layer store; copy or extract the vindex again".into())
            })?;
            // The header is the format authority for this store.
            // Recording it is what lets the MoE forward decode a
            // Q6_K (MXFP4-transcoded) store as Q6_K instead of
            // assuming Q4_K.
            per_layer_ffn_format.insert(l, header.format.registry_tag().to_string());
            // The arrangement facts travel with the format, for
            // the same reason: a reader that takes the format and
            // derives the rest is the reader that serves an
            // interleaved bank as contiguous halves.
            per_layer_ffn_arrangement.insert(
                l,
                larql_models::weights::PerLayerFfnArrangement {
                    split_scales: header.scale_binding.is_split(),
                    gate_up_layout: header.fused_row_layout,
                },
            );
            // Use the shared key builder from larql-models so the
            // loader and `ModelWeights::get_layer_entry_bytes` stay
            // in lockstep. Drift here causes silent None returns.
            for (e, entry) in header.entries.iter().enumerate() {
                if !expert_in_shard(e, expert_filter) {
                    continue;
                }
                let mut record = |slot: &str, r: &super::super::write_layers::StoredRange| {
                    packed_byte_ranges.insert(
                        larql_models::weights::per_layer_ffn_key(l, e, slot),
                        (filename.clone(), r.offset, r.len),
                    );
                };
                record(larql_models::weights::PER_LAYER_FFN_GATE_UP, &entry.gate_up);
                record(larql_models::weights::PER_LAYER_FFN_DOWN, &entry.down);
                // Exponent streams, present exactly for a
                // split-scale store. Registering them under their
                // own slots keeps `payload_offset / 16` — a
                // physical-placement coincidence, not a format
                // property — out of every consumer.
                if let Some(r) = &entry.gate_up_scales {
                    record(larql_models::weights::PER_LAYER_FFN_GATE_UP_SCALES, r);
                }
                if let Some(r) = &entry.down_scales {
                    record(larql_models::weights::PER_LAYER_FFN_DOWN_SCALES, r);
                }
            }
            packed_mmaps.insert(filename, mmap);
        }
    }

    // k-quant LM head (Q4_K of the output projection) — dequant to f32.
    // Resolves the new `lm_head_kquant.bin` first; falls back to the
    // legacy `lm_head_q4.bin` for vindexes built before the rename. If
    // absent, `resolve` decides whether the embeddings may stand in.
    let lm_head_loaded = lm_head::read_kquant(dir, &config)?;

    let cfg = arch.config();
    let embed = embed.into_shared();
    let lm_head = lm_head::resolve(lm_head_loaded, &embed, arch.as_ref(), config.extract_level)?;

    Ok(ModelWeights {
        tensors,
        vectors,
        raw_bytes: std::collections::HashMap::new(),
        skipped_tensors: Vec::new(),
        packed_mmaps,
        packed_byte_ranges,
        per_layer_ffn_format,
        per_layer_ffn_arrangement,
        embed,
        lm_head,
        position_embed: None,
        num_layers: cfg.num_layers,
        hidden_size: cfg.hidden_size,
        intermediate_size: cfg.intermediate_size,
        vocab_size: config.vocab_size,
        head_dim: cfg.head_dim,
        num_q_heads: cfg.num_q_heads,
        num_kv_heads: cfg.num_kv_heads,
        rope_base: cfg.rope_base,
        arch,
    })
}
