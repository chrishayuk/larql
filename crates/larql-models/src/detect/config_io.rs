//! Loading `config.json` from a model directory and enforcing presence
//! of fields without a defensible architecture-class default.
//!
//! Silently defaulting topology fields (the historical behaviour) makes a
//! "wrong directory" / "incomplete download" surface as a panic deep in
//! the extract pipeline (issue #22 — `could not broadcast array from
//! shape: [2560] to: [2048]`). Failing here keeps the error message
//! attached to the actual cause.

use std::path::{Path, PathBuf};

use super::ModelError;

/// HF-convention config file name read from a model directory.
pub(super) const CONFIG_FILE_NAME: &str = "config.json";

/// Most layers a config may declare. Every per-layer loop and table is sized
/// from the declaration, so an unbounded one is unbounded work; no released
/// model comes within an order of magnitude of this.
pub(crate) const MAX_NUM_HIDDEN_LAYERS: usize = 4096;

/// Nested-config wrapper used by multimodal models (Gemma 3 IT, Gemma 4).
pub(super) const CONFIG_KEY_TEXT_CONFIG: &str = "text_config";

/// Nested-config wrapper used by speech models whose backbone is a text
/// LM nested under `language_config` (MOSS-TTS-Realtime).
pub(super) const CONFIG_KEY_LANGUAGE_CONFIG: &str = "language_config";

// JSON keys for required topology fields. These have no defensible
// architecture-class default — silently substituting a guess masks real
// "wrong directory" / "incomplete download" failure modes and surfaces
// later as a broadcast/matmul panic.
// GPT-2 / GPT-style configs use legacy names (`n_embd`, `n_layer`, `n_head`,
// `n_inner`); modern HF Llama-style configs use the canonical names below.
// The parser reads from either via the alias lists.

/// Aliases for `hidden_size`. GPT-2 family uses `n_embd`, BLOOM `n_embed`.
pub(super) const CONFIG_KEY_HIDDEN_SIZE_ALIASES: &[&str] =
    &["hidden_size", "n_embd", "n_embed", "d_model"];

/// Aliases for `num_hidden_layers`. GPT-2 family uses `n_layer`.
pub(super) const CONFIG_KEY_NUM_HIDDEN_LAYERS_ALIASES: &[&str] = &["num_hidden_layers", "n_layer"];

/// Aliases for `intermediate_size`. GPT-2 sometimes sets `n_inner`; when it
/// doesn't, the parser fills in `4 * hidden_size` for `gpt2` model_type
/// (HF's model-side fallback in `GPT2Config.n_inner`). OPT spells it
/// `ffn_dim`.
pub(super) const CONFIG_KEY_INTERMEDIATE_SIZE_ALIASES: &[&str] =
    &["intermediate_size", "n_inner", "ffn_dim"];
/// A DERIVED checkpoint's per-layer dense-FFN width (E30 static shards):
/// one entry per layer, each the row count of that layer's `gate_proj` /
/// `up_proj` and the column count of its `down_proj`. LARQL's own key —
/// no upstream config spells a per-layer dense width — read under
/// `text_config` first, then at the top level, like every topology field.
pub(super) const CONFIG_KEY_FFN_INTERMEDIATE_SIZE_BY_LAYER: &str =
    "larql_ffn_intermediate_size_by_layer";

/// Aliases for `num_attention_heads`. GPT-2 family uses `n_head`.
pub(super) const CONFIG_KEY_NUM_ATTENTION_HEADS_ALIASES: &[&str] =
    &["num_attention_heads", "n_head"];

// Canonical (first-of-alias-list) names. Only consumed from the test
// module today; production code reads through the alias lists above.
#[cfg(test)]
pub(super) const CONFIG_KEY_HIDDEN_SIZE: &str = CONFIG_KEY_HIDDEN_SIZE_ALIASES[0];
#[cfg(test)]
pub(super) const CONFIG_KEY_NUM_HIDDEN_LAYERS: &str = CONFIG_KEY_NUM_HIDDEN_LAYERS_ALIASES[0];
#[cfg(test)]
pub(super) const CONFIG_KEY_INTERMEDIATE_SIZE: &str = CONFIG_KEY_INTERMEDIATE_SIZE_ALIASES[0];

/// Fields whose absence makes the config unsuitable for inferring topology.
/// Each entry is an alias list; the field counts as present when *any*
/// alias resolves under top-level or `text_config`. Topology fields have
/// no defensible architecture-class default — silently substituting one
/// masks "wrong directory" / "incomplete download" failures and surfaces
/// later as a broadcast/matmul panic.
pub(super) const REQUIRED_CONFIG_FIELDS: &[&[&str]] = &[
    CONFIG_KEY_HIDDEN_SIZE_ALIASES,
    CONFIG_KEY_NUM_HIDDEN_LAYERS_ALIASES,
    CONFIG_KEY_INTERMEDIATE_SIZE_ALIASES,
];

/// Resolve the conventional `<model_dir>/config.json` path.
pub(super) fn config_path(model_dir: &Path) -> PathBuf {
    model_dir.join(CONFIG_FILE_NAME)
}

/// Read and parse a `config.json` at the given path.
///
/// Returns [`ModelError::ConfigMissing`] when the file does not exist,
/// rather than the prior behavior of synthesising an empty `{}` and
/// letting magic-number defaults pretend the model was successfully
/// described.
pub(super) fn read_config_json(config_path: &Path) -> Result<serde_json::Value, ModelError> {
    if !config_path.exists() {
        return Err(ModelError::ConfigMissing(config_path.to_path_buf()));
    }
    let text = std::fs::read_to_string(config_path)?;
    // The judged non-finite boundary (config::nonfinite_json): bare
    // Python `Infinity`/`NaN` literals parse as the strings they spell.
    Ok(crate::config::nonfinite_json::parse_config_json(&text)?)
}

/// Fail loudly when a parsed config is missing any field whose silent
/// default would diverge from a real model's topology. Top-level, nested
/// `text_config` (multimodal) and nested `language_config` (speech)
/// layouts are all accepted; a field counts as present when *any* of its
/// aliases (e.g. `hidden_size` or `n_embd`) resolves under any layout.
pub(super) fn require_config_fields(
    config: &serde_json::Value,
    config_path: &Path,
) -> Result<(), ModelError> {
    let text_config = config
        .get(CONFIG_KEY_TEXT_CONFIG)
        .or_else(|| config.get(CONFIG_KEY_LANGUAGE_CONFIG))
        .unwrap_or(config);
    let model_type = text_config
        .get("model_type")
        .or_else(|| config.get("model_type"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    // A family that derives its FFN width (GPT-2) or has no FFN at all
    // (Mamba2) does not require `intermediate_size` to be declared.
    let skip_intermediate = super::registry::find_architecture(model_type).is_some_and(|e| {
        e.config_defaults.intermediate_size != super::registry::IntermediateSize::Required
    });
    let missing: Vec<&'static str> = REQUIRED_CONFIG_FIELDS
        .iter()
        .filter_map(|aliases| {
            if skip_intermediate && aliases == &CONFIG_KEY_INTERMEDIATE_SIZE_ALIASES {
                return None;
            }
            // A family's own spelling of the same field (GPT-Neo's
            // `num_layers` / `num_heads`) counts for it.
            let family_key = super::registry::find_architecture(model_type).and_then(|e| {
                if aliases == &CONFIG_KEY_NUM_HIDDEN_LAYERS_ALIASES {
                    e.config_defaults.layer_count_key
                } else if aliases == &CONFIG_KEY_NUM_ATTENTION_HEADS_ALIASES {
                    e.config_defaults.head_count_key
                } else {
                    None
                }
            });
            let present = aliases.iter().copied().chain(family_key).any(|alias| {
                text_config.get(alias).and_then(|v| v.as_u64()).is_some()
                    || config.get(alias).and_then(|v| v.as_u64()).is_some()
            });
            if present {
                None
            } else {
                // Report the canonical (first-listed) name as the missing field.
                Some(aliases[0])
            }
        })
        .collect();
    if !missing.is_empty() {
        return Err(ModelError::ConfigFieldsMissing {
            path: config_path.to_path_buf(),
            missing,
        });
    }
    let family_layers_key = super::registry::find_architecture(model_type)
        .and_then(|e| e.config_defaults.layer_count_key);
    let declared_layers = CONFIG_KEY_NUM_HIDDEN_LAYERS_ALIASES
        .iter()
        .copied()
        .chain(family_layers_key)
        .find_map(|key| read_aliased_u64(config, text_config, &[key]));
    // Before the architecture is built: constructors size per-layer tables.
    if let Some(layers) = declared_layers.filter(|&n| n > MAX_NUM_HIDDEN_LAYERS as u64) {
        return Err(ModelError::Parse(format!(
            "{}: declares {layers} layers, more than the {MAX_NUM_HIDDEN_LAYERS} this build accepts",
            config_path.display()
        )));
    }
    Ok(())
}

/// Read the first alias under `text_config` or top-level. Returns `None`
/// when no alias resolves to a `u64`.
pub(super) fn read_aliased_u64(
    config: &serde_json::Value,
    text_config: &serde_json::Value,
    aliases: &[&str],
) -> Option<u64> {
    aliases.iter().find_map(|key| {
        text_config
            .get(*key)
            .and_then(|v| v.as_u64())
            .or_else(|| config.get(*key).and_then(|v| v.as_u64()))
    })
}
