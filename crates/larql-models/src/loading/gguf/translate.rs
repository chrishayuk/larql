//! Undo the value changes llama.cpp's converter makes to a checkpoint.
//!
//! Renaming a tensor is not enough where the converter also rewrote it. Two
//! rewrites exist for the tensors this loader reads, and each has its inverse
//! here, driven by what the architecture and the registry declare.

use crate::config::ModelArchitecture;
use crate::detect::{gguf_qk_row_layout, GgufQkRowLayout, ModelError};

/// A rotary pair is two rows.
const ROWS_PER_PAIR: usize = 2;
const WEIGHT_SUFFIX: &str = ".weight";
const BIAS_SUFFIX: &str = ".bias";

/// What the converter did to one tensor's values.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum ConverterRewrite {
    /// Added a constant. ggml's norm op has no offset, so `1 + w` is baked in
    /// for families that learn `w`; the architecture adds it at run time.
    Offset(f32),
    /// Interleaved the rows of each head (see [`gguf_qk_row_layout`]).
    InterleavedRows { heads: usize },
}

/// Restore one GGUF tensor's values to what the original checkpoint held, in
/// place. Most tensors were not rewritten and are left alone.
///
/// - `key`: the HF-style name, from [`super::normalize_gguf_key_for_arch`]
///   with the architecture's `key_prefixes_to_strip` removed.
/// - `shape`: `[rows, columns]` or `[len]`, row-major, after any
///   re-orientation to the HF layout.
/// - `gguf_architecture`: the file's own `general.architecture`
///   ([`super::GgufFile::architecture`]), which decides the row order; two GGUF
///   architectures can resolve to one `arch`.
///
/// Call it exactly once per tensor, on dequantised values. It fails when the
/// original order cannot be established.
pub fn restore_checkpoint_values(
    key: &str,
    shape: &[usize],
    values: &mut [f32],
    gguf_architecture: &str,
    arch: &dyn ModelArchitecture,
) -> Result<(), ModelError> {
    match converter_rewrite(key, gguf_architecture, arch)? {
        None => {}
        Some(ConverterRewrite::Offset(offset)) => values.iter_mut().for_each(|v| *v -= offset),
        Some(ConverterRewrite::InterleavedRows { heads }) => {
            let rows = shape.first().copied().unwrap_or(0);
            let source = split_half_source_rows(rows, heads, key)?;
            if shape.iter().product::<usize>() != values.len() {
                return Err(ModelError::Parse(format!(
                    "{key}: shape {shape:?} does not describe {} values",
                    values.len()
                )));
            }
            let columns = values.len() / rows.max(1);
            let interleaved = values.to_vec();
            for (row, &from) in source.iter().enumerate() {
                values[row * columns..(row + 1) * columns]
                    .copy_from_slice(&interleaved[from * columns..(from + 1) * columns]);
            }
        }
    }
    Ok(())
}

/// How the converter rewrote `key`, if it did.
pub(super) fn converter_rewrite(
    key: &str,
    gguf_architecture: &str,
    arch: &dyn ModelArchitecture,
) -> Result<Option<ConverterRewrite>, ModelError> {
    let offset = |offset: f32| (offset != 0.0).then_some(ConverterRewrite::Offset(offset));
    if key == arch.final_norm_key() {
        return Ok(offset(arch.norm_weight_offset()));
    }
    let Some(layer) = key.split('.').find_map(|part| part.parse::<usize>().ok()) else {
        return Ok(None);
    };
    let block_norms = [
        Some(arch.input_layernorm_key(layer)),
        Some(arch.post_attention_layernorm_key(layer)),
        arch.pre_feedforward_layernorm_key(layer),
        arch.post_feedforward_layernorm_key(layer),
    ];
    if block_norms.iter().flatten().any(|norm| norm == key) {
        return Ok(offset(arch.norm_weight_offset()));
    }
    let qk_norms = [arch.attn_q_norm_key(layer), arch.attn_k_norm_key(layer)];
    if qk_norms.iter().flatten().any(|norm| norm == key) {
        return Ok(offset(arch.qk_norm_weight_offset()));
    }

    let layout = gguf_qk_row_layout(gguf_architecture);
    if layout == GgufQkRowLayout::HfOrder {
        return Ok(None);
    }
    let q_heads = arch.num_q_heads_for_layer(layer);
    let kv_heads = arch.num_kv_heads_for_layer(layer);
    let heads = if names_projection(key, &arch.attn_q_key(layer)) {
        q_heads
    } else if names_projection(key, &arch.attn_k_key(layer)) {
        kv_heads
    } else {
        return Ok(None);
    };
    if layout == GgufQkRowLayout::InterleavedForEqualHeads && q_heads != kv_heads {
        return Err(ModelError::Parse(format!(
            "GGUF architecture \"{gguf_architecture}\" with {q_heads} attention heads and \
             {kv_heads} key/value heads: the converter's row order for {key} is not established \
             for unequal head counts. Convert from the original safetensors checkpoint instead"
        )));
    }
    Ok(Some(ConverterRewrite::InterleavedRows { heads }))
}

/// Whether `key` is the projection's weight, or the bias beside it.
fn names_projection(key: &str, weight_key: &str) -> bool {
    key == weight_key
        || key
            .strip_suffix(BIAS_SUFFIX)
            .is_some_and(|stem| weight_key.strip_suffix(WEIGHT_SUFFIX) == Some(stem))
}

/// For each HF row, the GGUF row that holds it.
///
/// The converter reshapes `(heads, 2, pairs)` and swaps the last two axes, so
/// within a head GGUF row `2 * pair + half` is HF row `half * pairs + pair`.
fn split_half_source_rows(rows: usize, heads: usize, what: &str) -> Result<Vec<usize>, ModelError> {
    if heads == 0 || !rows.is_multiple_of(heads * ROWS_PER_PAIR) {
        return Err(ModelError::Parse(format!(
            "{what}: {rows} rows do not divide into rotary pairs across {heads} heads"
        )));
    }
    let head_rows = rows / heads;
    let pairs = head_rows / ROWS_PER_PAIR;
    Ok((0..rows)
        .map(|row| {
            let (head, within) = (row / head_rows, row % head_rows);
            let (half, pair) = (within / pairs, within % pairs);
            head * head_rows + ROWS_PER_PAIR * pair + half
        })
        .collect())
}
