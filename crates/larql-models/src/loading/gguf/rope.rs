//! RoPE scaling as GGUF states it: `{arch}.rope.scaling.*` metadata, or a
//! `rope_freqs.weight` tensor of per-pair frequency divisors.
//!
//! Either is translated into the `rope_scaling` block `config.json` would
//! carry. A scheme this build cannot express is an error, because the model
//! would otherwise run with plain RoPE and read as working.

use serde_json::{json, Value};

use crate::config::{ROPE_TYPE_LINEAR, ROPE_TYPE_LLAMA3, ROPE_TYPE_YARN};
use crate::defaults::{
    LLAMA3_HIGH_FREQ_FACTOR_DEFAULT, LLAMA3_LOW_FREQ_FACTOR_DEFAULT,
    LLAMA3_ORIGINAL_MAX_POSITION_EMBEDDINGS_DEFAULT, ROPE_BASE_DEFAULT,
};
use crate::detect::ModelError;

use super::constants::*;
use super::types::GgufFile;

/// GGUF's spelling of "no scaling".
const GGUF_ROPE_SCALING_NONE: &str = "none";
const UNSCALED: f64 = 1.0;
/// Divisor at and above which a pair does not rotate at all. The Gemma 4
/// exporter writes 1e30 for the pairs a proportional rotary leaves alone.
const UNROTATED_DIVISOR: f64 = 1e29;
/// Relative tolerance when recognising a frequency table: the file stores f32.
const DIVISOR_TOLERANCE: f64 = 1e-4;
/// Tolerance on a declared YaRN attention factor against the one implied by
/// its scaling factor.
const YARN_AMPLITUDE_TOLERANCE: f64 = 1e-3;

/// The `rope_scaling` block the metadata declares, `None` when it declares no
/// scaling, or an error naming what this build cannot run.
pub(super) fn declared_rope_scaling(gguf: &GgufFile) -> Result<Option<Value>, ModelError> {
    let scaling_type = declared_type(gguf);
    let factor = declared_factor(gguf);
    match scaling_type.as_deref() {
        Some(GGUF_ROPE_SCALING_NONE) => Ok(None),
        // llama.cpp applies a factor with no type as a linear divisor.
        None | Some("") | Some(ROPE_TYPE_LINEAR) => Ok((factor != UNSCALED)
            .then(|| json!({ "rope_type": ROPE_TYPE_LINEAR, "factor": factor }))),
        Some(ROPE_TYPE_YARN) => yarn(gguf, factor).map(Some),
        Some(other) => Err(ModelError::Parse(format!(
            "GGUF rope scaling type \"{other}\" is not supported (supported: none, \
             {ROPE_TYPE_LINEAR}, {ROPE_TYPE_YARN}, and Llama 3 frequency tables). The model would \
             run with the wrong rotary frequencies"
        ))),
    }
}

/// What to write in the config when [`declared_rope_scaling`] refuses: the type
/// as declared, so config validation refuses it too instead of seeing a model
/// that scales nothing.
pub(super) fn undeclarable_rope_scaling(gguf: &GgufFile) -> Value {
    json!({
        "rope_type": declared_type(gguf).unwrap_or_default(),
        "factor": declared_factor(gguf),
    })
}

fn declared_type(gguf: &GgufFile) -> Option<String> {
    gguf.arch_value(GGUF_ROPE_SCALING_TYPE)
        .and_then(|v| v.as_str())
        .map(str::to_ascii_lowercase)
}

fn declared_factor(gguf: &GgufFile) -> f64 {
    gguf.arch_f64(GGUF_ROPE_SCALING_FACTOR)
        .or_else(|| gguf.arch_f64(GGUF_ROPE_SCALE_LINEAR))
        // Zero is llama.cpp's "not set".
        .filter(|&factor| factor != 0.0)
        .unwrap_or(UNSCALED)
}

fn yarn(gguf: &GgufFile, factor: f64) -> Result<Value, ModelError> {
    // Both change the attention amplitude in ways the file does not fully
    // state: llama.cpp derives the multiplier's effect from an assumed
    // `mscale`, and rescales it per architecture.
    for key in [GGUF_ROPE_YARN_LOG_MULTIPLIER, GGUF_ROPE_SCALING_ATTN_FACTOR] {
        let neutral = if key == GGUF_ROPE_YARN_LOG_MULTIPLIER {
            0.0
        } else {
            UNSCALED
        };
        if let Some(value) = gguf.arch_f64(key).filter(|&v| v != neutral) {
            return Err(unsupported_yarn(key, value));
        }
    }
    if let Some(value) = gguf
        .arch_f64(GGUF_ROPE_YARN_EXT_FACTOR)
        .filter(|&v| v != UNSCALED)
    {
        return Err(unsupported_yarn(GGUF_ROPE_YARN_EXT_FACTOR, value));
    }
    let implied_amplitude = if factor > UNSCALED {
        0.1 * factor.ln() + 1.0
    } else {
        UNSCALED
    };
    if let Some(value) = gguf
        .arch_f64(GGUF_ROPE_YARN_ATTN_FACTOR)
        .filter(|v| (v - implied_amplitude).abs() > YARN_AMPLITUDE_TOLERANCE)
    {
        return Err(unsupported_yarn(GGUF_ROPE_YARN_ATTN_FACTOR, value));
    }
    // llama.cpp's own fallback when the pre-training window is not stated.
    let original_context = [GGUF_ROPE_SCALING_ORIGINAL_CONTEXT, GGUF_CONTEXT_LENGTH]
        .into_iter()
        .find_map(|key| gguf.arch_u32_opt(key).filter(|&v| v > 0))
        .ok_or_else(|| {
            ModelError::Parse(format!(
                "GGUF declares YaRN rope scaling without `{GGUF_ROPE_SCALING_ORIGINAL_CONTEXT}` \
                 or `{GGUF_CONTEXT_LENGTH}`; its frequencies are undefined without one"
            ))
        })?;
    let mut block = json!({
        "rope_type": ROPE_TYPE_YARN,
        "factor": factor,
        "original_max_position_embeddings": original_context,
    });
    for (gguf_key, hf_key) in [
        (GGUF_ROPE_YARN_BETA_FAST, "beta_fast"),
        (GGUF_ROPE_YARN_BETA_SLOW, "beta_slow"),
    ] {
        if let Some(value) = gguf.arch_f64(gguf_key) {
            block[hf_key] = json!(value);
        }
    }
    Ok(block)
}

fn unsupported_yarn(key: &str, value: f64) -> ModelError {
    ModelError::Parse(format!(
        "GGUF YaRN rope scaling sets `{key}` = {value}, which this build does not apply. Convert \
         from the original safetensors checkpoint instead"
    ))
}

/// Fold a `rope_freqs.weight` table into `config`.
///
/// The converter writes one divisor per rotary pair. Three tables are
/// recognised, each by recomputing it: all ones (no scaling), Llama 3's
/// wavelength bands, and the proportional partial rotary the architecture
/// already declares. Any other table is refused.
pub(super) fn apply_rope_freqs(divisors: &[f32], config: &mut Value) -> Result<(), ModelError> {
    let divisors: Vec<f64> = divisors.iter().map(|&d| f64::from(d)).collect();
    if divisors.iter().all(|&d| d == UNSCALED) {
        return Ok(());
    }
    let pairs = divisors.len();
    let rotated = divisors.iter().take_while(|&&d| d == UNSCALED).count();
    if divisors[rotated..].iter().all(|&d| d >= UNROTATED_DIVISOR) {
        let fraction = rotated as f64 / pairs as f64;
        if config[HF_PARTIAL_ROTARY_FACTOR].as_f64() == Some(fraction) {
            return Ok(());
        }
    }
    let rope_theta = config[HF_ROPE_THETA].as_f64().unwrap_or(ROPE_BASE_DEFAULT);
    let factor = divisors.iter().copied().fold(UNSCALED, f64::max);
    let matches_llama3 = divisors.iter().enumerate().all(|(pair, &stored)| {
        let expected = llama3_divisor(pair, pairs, rope_theta, factor);
        (stored - expected).abs() <= DIVISOR_TOLERANCE * expected
    });
    if !matches_llama3 {
        return Err(ModelError::Parse(format!(
            "{GGUF_ROPE_FREQS_TENSOR} holds a rotary frequency table this build does not \
             recognise ({pairs} pairs, largest divisor {factor}). Convert from the original \
             safetensors checkpoint instead"
        )));
    }
    config[HF_ROPE_SCALING] = json!({
        "rope_type": ROPE_TYPE_LLAMA3,
        "factor": factor,
        "low_freq_factor": LLAMA3_LOW_FREQ_FACTOR_DEFAULT,
        "high_freq_factor": LLAMA3_HIGH_FREQ_FACTOR_DEFAULT,
        "original_max_position_embeddings": LLAMA3_ORIGINAL_MAX_POSITION_EMBEDDINGS_DEFAULT,
    });
    Ok(())
}

/// Llama 3's divisor for one rotary pair at the published band factors: one
/// below the high-frequency wavelength, `factor` above the low-frequency one,
/// and an interpolation between.
fn llama3_divisor(pair: usize, pairs: usize, rope_theta: f64, factor: f64) -> f64 {
    let wavelength = std::f64::consts::TAU * rope_theta.powf(pair as f64 / pairs as f64);
    let context = LLAMA3_ORIGINAL_MAX_POSITION_EMBEDDINGS_DEFAULT;
    if wavelength < context / LLAMA3_HIGH_FREQ_FACTOR_DEFAULT {
        return UNSCALED;
    }
    if wavelength > context / LLAMA3_LOW_FREQ_FACTOR_DEFAULT {
        return factor;
    }
    let smooth = (context / wavelength - LLAMA3_LOW_FREQ_FACTOR_DEFAULT)
        / (LLAMA3_HIGH_FREQ_FACTOR_DEFAULT - LLAMA3_LOW_FREQ_FACTOR_DEFAULT);
    1.0 / ((1.0 - smooth) / factor + smooth)
}
