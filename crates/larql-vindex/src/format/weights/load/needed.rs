//! Which files a vindex must hold to load at a given level.
//!
//! `larql slice` asks before it copies anything. The answer comes from the
//! rule the loaders apply, so a slice cannot declare a level that its own
//! files do not satisfy.

use std::collections::BTreeSet;
use std::path::Path;

use super::super::write_f32::WeightEntry;
use super::entry::{may_be_sliced_away, LM_HEAD_KEY};
use crate::config::types::QuantFormat;
use crate::config::ExtractLevel;
use crate::error::VindexError;
use crate::format::filenames::*;
use crate::format::load::load_vindex_config;

/// The weight files a copy of the vindex at `dir` needs to load at
/// `level`, by name. A name is listed whether or not `dir` has the file.
///
/// Three things are the caller's own choice and are not listed: the
/// embeddings and the gate vectors, which a remote server may hold, and the
/// quantised attention and FFN stores, which carry their own manifests.
pub fn weight_files_needed(
    dir: &Path,
    level: ExtractLevel,
) -> Result<BTreeSet<String>, VindexError> {
    let config = load_vindex_config(dir)?;
    let arch = super::arch_from_vindex_config(&config)
        .ok_or_else(|| VindexError::Parse("vindex missing model_config in index.json".into()))?;
    let manifest = std::fs::read_to_string(dir.join(WEIGHT_MANIFEST_JSON)).map_err(|e| {
        VindexError::Parse(format!(
            "read {WEIGHT_MANIFEST_JSON} in {}: {e}",
            dir.display()
        ))
    })?;
    let entries: Vec<WeightEntry> =
        serde_json::from_str(&manifest).map_err(|e| VindexError::Parse(e.to_string()))?;

    // The float loader checks the per-layer embeddings at every level.
    let always_per_layer = config.quant == QuantFormat::None && arch.has_per_layer_embeddings();
    let mut needed = BTreeSet::from([WEIGHT_MANIFEST_JSON.to_string()]);
    let mut head = None;
    for entry in &entries {
        let file = match entry.file.as_str() {
            "" => MODEL_WEIGHTS_BIN,
            file => file,
        };
        if entry.key == LM_HEAD_KEY {
            head = Some(file);
        }
        if !may_be_sliced_away(level, entry) || (always_per_layer && file == PLE_WEIGHTS_BIN) {
            needed.insert(file.to_string());
        }
    }
    // Attention ends in a projection, and only a model that shares its
    // embeddings can do without the head.
    if level.writes_attn() && !arch.output_head_reuses_embedding() {
        needed.insert(head.unwrap_or(LM_HEAD_KQUANT_BIN).to_string());
    }
    Ok(needed)
}
