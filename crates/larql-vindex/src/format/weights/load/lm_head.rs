//! The output projection a loader hands back.

use std::path::Path;

use larql_models::quant::ggml::{k_quant_padded_cols, K_QUANT_BLOCK_ELEMS, Q4_K_BLOCK_BYTES};
use larql_models::{ModelArchitecture, WeightArray};
use ndarray::Array2;

use super::entry::LM_HEAD_KEY;
use crate::config::{ExtractLevel, VindexConfig};
use crate::error::VindexError;
use crate::format::filenames::resolve_lm_head_kquant;
use crate::format::kquant_rows::dequantize_matrix;

/// Format tag of the k-quant head store.
const HEAD_FORMAT: &str = "Q4_K";

/// The k-quant head file, dequantised; `None` when there is no such file.
pub(super) fn read_kquant(
    dir: &Path,
    config: &VindexConfig,
) -> Result<Option<WeightArray>, VindexError> {
    let path = resolve_lm_head_kquant(dir).bin;
    if !path.exists() {
        return Ok(None);
    }
    let named = |e: VindexError| VindexError::Parse(format!("{}: {e}", path.display()));
    let bytes = std::fs::read(&path)?;
    let (vocab, hidden) = (config.vocab_size, config.hidden_size);
    let format = crate::quant::registry::lookup(HEAD_FORMAT)
        .expect("the static k-quant registry lists Q4_K");
    // A checkpoint may pad its head past the vocabulary it declares. Only
    // the first `vocab` rows are tokens.
    let row = k_quant_padded_cols(hidden) / K_QUANT_BLOCK_ELEMS * Q4_K_BLOCK_BYTES;
    let store = match vocab.checked_mul(row) {
        Some(len) if bytes.len() > len && bytes.len().is_multiple_of(row) => &bytes[..len],
        _ => &bytes[..],
    };
    let values = dequantize_matrix(format, store, vocab, hidden).map_err(named)?;
    Array2::from_shape_vec((vocab, hidden), values)
        .map(|head| Some(head.into_shared()))
        .map_err(|e| named(VindexError::Parse(e.to_string())))
}

/// `found`, or the embeddings where the model shares them.
///
/// A model that declares separate embeddings and has no head left has lost
/// it. Its embeddings would still produce fluent text, from the wrong
/// projection. A slice with no attention never projects, so it gets an
/// empty head, which nothing can sample from by accident.
pub(super) fn resolve(
    found: Option<WeightArray>,
    embed: &WeightArray,
    arch: &dyn ModelArchitecture,
    level: ExtractLevel,
) -> Result<WeightArray, VindexError> {
    match found {
        Some(head) => Ok(head),
        None if arch.output_head_reuses_embedding() => Ok(embed.clone()),
        None if !level.writes_attn() => Ok(empty()),
        None => Err(VindexError::Parse(format!(
            "the vindex has no `{LM_HEAD_KEY}` and the model declares \
             tie_word_embeddings: false, so the embeddings cannot stand in for it; add the \
             `lm_head` part to the slice, or extract the model again"
        ))),
    }
}

/// A head with no rows, for a caller that computes no logits.
pub(super) fn empty() -> WeightArray {
    Array2::<f32>::zeros((0, 0)).into_shared()
}
