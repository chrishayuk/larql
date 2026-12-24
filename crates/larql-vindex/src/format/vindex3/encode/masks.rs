//! Stored attention-mask buffers, checked against the declaration that
//! claims to reproduce them.
//!
//! A family may name registered buffers its checkpoint serialises
//! (`larql_models::config::NonParameterBuffer` — GPT-2's `attn.bias`,
//! GPT-Neo's `attn.attention.bias`); the inventory moves them out of the
//! operand estate. That exclusion is a CLAIM — "this layer's declared
//! span computes exactly this mask" — and this module verifies it from
//! the stored bytes before any container is written, and again at G4:
//!
//! ```text
//! causal mask   [1, 1, n, n], nonzero exactly where key j is visible to
//!               query i under the layer's declared span: j <= i on a full
//!               layer, i - window < j <= i on a sliding one
//! mask fill     a scalar at or below MASK_FILL_CEILING (-1e3), whose
//!               softmax weight underflows to exactly zero in f32
//! rotary freqs  [rotary_dim / 2], equal to theta^(-2i / rotary_dim) for
//!               the layer's declared base and rotary width, within the
//!               rounding of the dtype it was saved in
//! ```
//!
//! A buffer that disagrees refuses the encode by name. Nothing is ever
//! excluded unchecked: a buffer whose layer has no declared span, or
//! whose dtype this module cannot read, refuses too.

use std::collections::BTreeMap;

use larql_models::config::BufferKind;
use larql_models::inventory::derive::ExcludedTensor;
use larql_models::inventory::ArchitectureInventory;

use super::source::TensorSource;
use crate::error::VindexError;
use crate::format::vindex3::graph::policy::{AttentionLayerPolicy, AttentionSpan};
use crate::format::vindex3::graph::{ComponentRole, SystemGraph};
use larql_models::config::{PositionPolicy, RotaryFrequencyBasis};

/// A fill at or below this makes a masked score's weight exactly zero:
/// `exp(-1e3)` underflows f32 (and f64) whatever the visible scores are.
/// Every GPT-2-lineage checkpoint stores `-1e4` or `finfo.min`; a BF16 copy
/// of `-1e4` rounds to `-9984`, which is why the ceiling is not `-1e4`.
pub const MASK_FILL_CEILING: f32 = -1e3;

/// Check every excluded buffer of every artifact. `Ok(n)` is the number
/// checked; the first disagreement is an error naming the tensor.
pub fn check_excluded_buffers(
    graph: &SystemGraph,
    named: &[(String, ArchitectureInventory)],
    sources: &BTreeMap<&str, &dyn TensorSource>,
) -> Result<usize, VindexError> {
    let mut checked = 0;
    for (artifact, inventory) in named {
        if inventory.tensors.excluded.is_empty() {
            continue;
        }
        let source = sources.get(artifact.as_str()).ok_or_else(|| {
            VindexError::Parse(format!("no payload source for artifact `{artifact}`"))
        })?;
        let component = graph
            .components
            .iter()
            .find(|c| &c.source_artifact == artifact && c.role == ComponentRole::PrimaryText);
        let table = component.and_then(|c| c.attention.as_ref());
        let head_dim = component
            .and_then(|c| c.execution.as_ref())
            .and_then(|e| e.attention.as_ref())
            .map(|a| a.head_dim);
        for buffer in &inventory.tensors.excluded {
            check_one(buffer, table.map(Vec::as_slice), head_dim, *source).map_err(|e| {
                VindexError::Parse(format!("refusing to exclude `{}`: {e}", buffer.name))
            })?;
            checked += 1;
        }
    }
    Ok(checked)
}

fn check_one(
    buffer: &ExcludedTensor,
    table: Option<&[AttentionLayerPolicy]>,
    head_dim: Option<usize>,
    source: &dyn TensorSource,
) -> Result<(), String> {
    let mut bytes = Vec::new();
    source
        .stream_payload(&buffer.name, &mut bytes, &mut |_| {})
        .map_err(|e| e.to_string())?;
    let values = decode(&buffer.dtype, &bytes)?;
    match buffer.kind {
        BufferKind::MaskFill => match values.as_slice() {
            [fill] if *fill <= MASK_FILL_CEILING => Ok(()),
            [fill] => Err(format!(
                "the mask fill is {fill}, above {MASK_FILL_CEILING}: a masked score would keep \
                 weight, which no declared span computes"
            )),
            other => Err(format!(
                "a mask fill holds one value, found {}",
                other.len()
            )),
        },
        BufferKind::RotaryFrequencies => {
            let layer = layer_of(&buffer.name)
                .ok_or("the buffer names no layer, so no declared rotation can answer for it")?;
            let policy = table
                .and_then(|t| t.get(layer))
                .ok_or_else(|| format!("layer {layer} has no declared position policy"))?;
            let head_dim = head_dim.ok_or("the component declares no head width")?;
            check_rotary(layer, &policy.position, head_dim, &buffer.dtype, &values)
        }
        BufferKind::CausalMask => {
            let n = match buffer.shape.as_slice() {
                [1, 1, a, b] if a == b => *a,
                other => return Err(format!("a causal mask is [1, 1, n, n], found {other:?}")),
            };
            let layer = layer_of(&buffer.name)
                .ok_or("the buffer names no layer, so no declared span can answer for it")?;
            let policy = table
                .and_then(|t| t.get(layer))
                .ok_or_else(|| format!("layer {layer} has no declared attention span"))?;
            let visible: Box<dyn Fn(usize, usize) -> bool> = match (policy.span, policy.window) {
                (Some(AttentionSpan::Full), _) => Box::new(|i, j| j <= i),
                (Some(AttentionSpan::Sliding), Some(w)) => {
                    Box::new(move |i, j| j <= i && j + w > i)
                }
                (span, window) => {
                    return Err(format!(
                        "layer {layer}'s span {span:?} (window {window:?}) has no mask form to \
                         check against"
                    ))
                }
            };
            for i in 0..n {
                for j in 0..n {
                    let stored = values[i * n + j] != 0.0;
                    if stored != visible(i, j) {
                        return Err(format!(
                            "layer {layer}: stored mask at query {i}, key {j} is {stored}, the \
                             declared span says {}",
                            visible(i, j)
                        ));
                    }
                }
            }
            Ok(())
        }
    }
}

/// Stored inverse frequencies against the declared rotation. They are never
/// an operand: executing a copy rounded to F16 would rotate by angles the
/// reference, which recomputes them, never uses.
fn check_rotary(
    layer: usize,
    position: &PositionPolicy,
    head_dim: usize,
    dtype: &str,
    values: &[f32],
) -> Result<(), String> {
    let (theta, width) = match position {
        PositionPolicy::Rope { theta } => (*theta, head_dim),
        PositionPolicy::PartialRope {
            theta,
            rotary_fraction,
            basis: RotaryFrequencyBasis::RotaryWidth,
        } => (*theta, (head_dim as f64 * rotary_fraction) as usize),
        other => {
            return Err(format!(
                "layer {layer}'s position policy {other:?} has no frequency form to check against"
            ))
        }
    };
    if values.len() != width / 2 {
        return Err(format!(
            "layer {layer}: {} stored frequencies, the declared rotation of {width} dimensions \
             has {}",
            values.len(),
            width / 2
        ));
    }
    for (i, stored) in values.iter().enumerate() {
        let (relative, absolute) = rounding(dtype, *stored)?;
        let declared = theta.powf(-2.0 * i as f64 / width as f64);
        let error = (f64::from(*stored) - declared).abs();
        // NaN compares false, so it must not read as agreement.
        if error.is_nan() || error > declared * relative + absolute {
            return Err(format!(
                "layer {layer}: stored frequency {i} is {stored}, the declared base {theta} over \
                 {width} dimensions gives {declared}"
            ));
        }
    }
    Ok(())
}

/// The (relative, absolute) error a stored value may carry: one rounding
/// into `dtype`, the absolute part covering its subnormals, or one into
/// bf16 when the value is a bf16 one. A model trained in bf16 keeps that
/// rounding through any later save (Pythia 1B's F16 buffers). F32 is
/// allowed a few units: the reference computes the power in f32, not this
/// f64.
fn rounding(dtype: &str, stored: f32) -> Result<(f64, f64), String> {
    const F32_UNITS: f64 = 8.0;
    /// The f32 bits a bf16 value leaves zero.
    const BELOW_BF16: u32 = 0xFFFF;
    let single = F32_UNITS * f64::from(f32::EPSILON);
    let (relative, absolute) = match dtype {
        "F32" | "BF16" => (single, 0.0),
        "F16" => (2f64.powi(-11) + single, 2f64.powi(-25)),
        other => return Err(format!("dtype {other} is not a frequency dtype")),
    };
    let is_bf16 = stored.to_bits() & BELOW_BF16 == 0;
    let bf16 = if is_bf16 { 2f64.powi(-8) } else { 0.0 };
    Ok((relative + bf16, absolute))
}

/// The first all-digit segment of a tensor name: its layer.
fn layer_of(name: &str) -> Option<usize> {
    name.split('.').find_map(|s| s.parse().ok())
}

/// Every element as f32 (exact for the 0/1 and fill values a mask holds).
fn decode(dtype: &str, bytes: &[u8]) -> Result<Vec<f32>, String> {
    let f16 = |b: &[u8]| larql_models::quant::half::f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
    let bf16 = |b: &[u8]| larql_models::quant::half::bf16_to_f32(u16::from_le_bytes([b[0], b[1]]));
    Ok(match dtype {
        "F32" => bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect(),
        "F16" => bytes.chunks_exact(2).map(f16).collect(),
        "BF16" => bytes.chunks_exact(2).map(bf16).collect(),
        "BOOL" | "U8" => bytes.iter().map(|b| f32::from(*b)).collect(),
        "I8" => bytes.iter().map(|b| f32::from(*b as i8)).collect(),
        other => {
            return Err(format!(
                "dtype {other} is not a mask dtype this build reads"
            ))
        }
    })
}

#[cfg(test)]
mod tests;
