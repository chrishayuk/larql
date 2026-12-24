//! GGUF tensor names: translation to HF-style keys, and the refusal of any
//! tensor that translation does not know.
//!
//! GGUF spells `blk.N.attn_q.weight`; `ModelArchitecture` names
//! `layers.N.self_attn.q_proj.weight`. A tensor whose name no rule covers
//! would load under a key nothing reads, which looks exactly like a model
//! that never had it, so the loader refuses instead.

use crate::config::ModelArchitecture;
use crate::detect::{find_gguf_architecture, ModelError};

use super::constants::{GGUF_ROPE_FREQS_TENSOR, GGUF_TO_HF_KEY_REPLACEMENTS};
use super::types::{GgufFile, GgufTensorInfo};

const BLOCK_PREFIX: &str = "blk.";
/// Per-layer rotary frequency tables old converters wrote. They restate what
/// the config already determines, and llama.cpp skips them too.
const LEGACY_ROTARY_TABLE_STEM: &str = "attn_rot_embd.weight";
/// Shared-table stems that only load usefully when the architecture reads
/// QK-norm weights.
const Q_NORM_STEM: &str = "attn_q_norm.weight";
const K_NORM_STEM: &str = "attn_k_norm.weight";
const PARAMETER_SUFFIXES: [&str; 2] = ["weight", "bias"];
/// How many names an unmapped-tensor refusal spells out before counting.
const MAX_NAMES_IN_REFUSAL: usize = 5;

/// Normalize GGUF tensor key names to match HuggingFace conventions.
pub fn normalize_gguf_key(name: &str) -> String {
    // GGUF uses "blk.N.attn_q.weight" format
    // HF uses "model.layers.N.self_attn.q_proj.weight" format
    // We normalize to the HF style since that's what ModelArchitecture expects

    GGUF_TO_HF_KEY_REPLACEMENTS
        .iter()
        .fold(name.to_string(), |acc, (from, to)| acc.replace(from, to))
}

/// As [`normalize_gguf_key`], but arch-aware: a family whose layer layout the
/// shared table gets wrong (Gemma 2/3/4's four norms, OLMo-2's post-norms)
/// declares replacements on its registry row, and those run first.
pub fn normalize_gguf_key_for_arch(name: &str, arch: &str) -> String {
    family_rules(arch)
        .iter()
        .chain(GGUF_TO_HF_KEY_REPLACEMENTS)
        .fold(name.to_string(), |acc, (from, to)| acc.replace(from, to))
}

fn family_rules(gguf_architecture: &str) -> &'static [(&'static str, &'static str)] {
    find_gguf_architecture(gguf_architecture).map_or(&[][..], |e| e.gguf.key_replacements)
}

/// Whether the loader reads this tensor itself, or deliberately ignores it,
/// rather than handing it to the model under a key. Neither name is touched by
/// normalisation, so this answers for the GGUF spelling and the key alike.
pub(super) fn is_loader_owned(name: &str) -> bool {
    name == GGUF_ROPE_FREQS_TENSOR || name.ends_with(LEGACY_ROTARY_TABLE_STEM)
}

/// Only vectors and matrices have a place in `ModelWeights`. llama.cpp stacks
/// a mixture-of-experts layer into three-dimensional tensors; dropping them
/// would leave a model that loads and has no experts.
pub(super) fn refuse_unsupported_rank(info: &GgufTensorInfo) -> Result<(), ModelError> {
    if matches!(info.n_dims, 1 | 2) {
        return Ok(());
    }
    Err(ModelError::Parse(format!(
        "tensor {} has {} dimensions {:?}; the GGUF loader reads one- and two-dimensional tensors \
         only. Stacked mixture-of-experts tensors are stored this way: load the model from its \
         safetensors checkpoint instead",
        info.name, info.n_dims, info.dims,
    )))
}

/// Refuse a file holding tensors that cannot be loaded: of a rank
/// `ModelWeights` has no place for, or with a name this build does not map to
/// something `arch` reads.
///
/// Header-only, so a caller can run it before reading any data. `skip_key`
/// sees keys from [`normalize_gguf_key_for_arch`]; a tensor it skips is not
/// refused.
pub fn refuse_unloadable_tensors(
    gguf: &GgufFile,
    skip_key: &dyn Fn(&str) -> bool,
    arch: &dyn ModelArchitecture,
) -> Result<(), ModelError> {
    let gguf_architecture = gguf.architecture();
    for info in &gguf.tensor_infos {
        if !skip_key(&normalize_gguf_key_for_arch(info.name(), gguf_architecture)) {
            refuse_unsupported_rank(info)?;
        }
    }
    let unmapped: Vec<&str> = gguf
        .tensor_infos
        .iter()
        .map(|info| info.name())
        .filter(|name| !is_loader_owned(name))
        .filter(|name| {
            let key = normalize_gguf_key_for_arch(name, gguf_architecture);
            !skip_key(&key) && !is_mapped(name, &key, gguf_architecture, arch)
        })
        .collect();
    if unmapped.is_empty() {
        return Ok(());
    }
    let listed = unmapped
        .iter()
        .take(MAX_NAMES_IN_REFUSAL)
        .copied()
        .collect::<Vec<_>>()
        .join(", ");
    let more = match unmapped.len().saturating_sub(MAX_NAMES_IN_REFUSAL) {
        0 => String::new(),
        n => format!(" and {n} more"),
    };
    Err(ModelError::Parse(format!(
        "GGUF architecture \"{gguf_architecture}\" has {} tensor(s) this build does not map to \
         the \"{}\" architecture: {listed}{more}. Loading without them would change the model's \
         output; convert from the original safetensors checkpoint instead",
        unmapped.len(),
        arch.family(),
    )))
}

/// Whether a rule covers `name` exactly, and the architecture reads the
/// result. Matching is on the whole stem: the replacement fold itself works on
/// substrings, so an unknown `foo_output.weight` comes out of it changed
/// without having been understood.
fn is_mapped(name: &str, key: &str, gguf_architecture: &str, arch: &dyn ModelArchitecture) -> bool {
    let (layer, stem) = split_block(name);
    if let Some(layer) = layer {
        // BitNet's sub-norms: the architecture names the GGUF spelling itself.
        if arch.sub_norm_keys(layer).iter().any(|k| k == key) {
            return true;
        }
        if stem == Q_NORM_STEM {
            return arch.attn_q_norm_key(layer).is_some();
        }
        if stem == K_NORM_STEM {
            return arch.attn_k_norm_key(layer).is_some();
        }
    }
    family_rules(gguf_architecture)
        .iter()
        .chain(GGUF_TO_HF_KEY_REPLACEMENTS)
        .any(|(from, _)| {
            stem.strip_prefix(from)
                .is_some_and(|rest| rest.is_empty() || PARAMETER_SUFFIXES.contains(&rest))
        })
}

/// `blk.<N>.<stem>` as its layer and stem; a model-level name is its own stem.
fn split_block(name: &str) -> (Option<usize>, &str) {
    name.strip_prefix(BLOCK_PREFIX)
        .and_then(|rest| rest.split_once('.'))
        .and_then(|(layer, stem)| Some((Some(layer.parse().ok()?), stem)))
        .unwrap_or((None, name))
}
