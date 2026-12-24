//! One layer's rotary plan, resolved from the architecture's declared
//! [`PositionPolicy`].
//!
//! Every attention path (block, prefill, the decode steps, K/V recompute and
//! the GPU pipeline spec) takes its frequencies from [`layer_rope_plan`]. The
//! paths used to rebuild the plan from `rotary_fraction_for_layer`, which
//! cannot say *which width* the frequencies are taken over: layers declaring
//! HF's `proportional` class were rotated with the plain partial series, and
//! layers declaring no rotation at all were rotated in full.

use larql_models::config::{PositionPolicy, RotaryFrequencyBasis};
use larql_models::ModelArchitecture;

use super::{rope_freq_plan, rope_freq_plan_proportional, RopeFreqPlan, RopeFreqScaling};
use crate::forward_overrides::{
    effective_rope_freq_scaling, effective_rope_position_divisor_for_layer, layer_forced_global,
};

/// The whole head rotates.
const FULL_ROTARY: f64 = 1.0;

/// A declared position scheme these attention paths cannot run. Carried as an
/// error because the alternative, rotating at a default base, produces fluent
/// output from the wrong operator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnsupportedPosition {
    pub layer: usize,
    pub reason: String,
}

impl std::fmt::Display for UnsupportedPosition {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "layer {}: {}; this attention path cannot serve the model",
            self.layer, self.reason
        )
    }
}

impl std::error::Error for UnsupportedPosition {}

/// Resolve `layer`'s rotary plan over a head of `head_dim`.
///
/// The declared policy supplies the shape and the base; the diagnostic
/// overrides in [`crate::forward_overrides`] keep their precedence on top.
pub fn layer_rope_plan(
    arch: &dyn ModelArchitecture,
    layer: usize,
    head_dim: usize,
) -> Result<RopeFreqPlan, UnsupportedPosition> {
    let refuse = |reason: String| UnsupportedPosition { layer, reason };
    let (theta, fraction, basis) = match arch.position_policy_for_layer(layer) {
        PositionPolicy::None => return Ok(RopeFreqPlan::identity(head_dim)),
        PositionPolicy::Relative { d_rel, extent } => {
            return Err(refuse(format!(
                "relative position (d_rel {d_rel}, extent {extent}) is declared but not implemented"
            )))
        }
        PositionPolicy::Alibi => {
            return Err(refuse(
                "ALiBi (a per-head distance bias on the attention scores) is declared but not \
                 implemented on this path"
                    .to_string(),
            ))
        }
        PositionPolicy::InterleavedRope { rotary_dim, .. } => {
            return Err(refuse(format!(
                "an interleaved rotary (adjacent pairs over {rotary_dim} dimensions) is declared \
                 but not implemented on this path"
            )))
        }
        PositionPolicy::Rope { theta }
        | PositionPolicy::Linear { theta, .. }
        | PositionPolicy::Llama3 { theta, .. }
        | PositionPolicy::Yarn { theta, .. } => {
            (theta, FULL_ROTARY, RotaryFrequencyBasis::RotaryWidth)
        }
        PositionPolicy::PartialRope {
            theta,
            rotary_fraction,
            basis,
        } => (theta, rotary_fraction, basis),
        // Text positions are equal on all three axes, where the multi-axis
        // rotary is exactly the partial rotary of the same fraction.
        PositionPolicy::MRope {
            theta,
            rotary_fraction,
            basis: basis @ RotaryFrequencyBasis::RotaryWidth,
            ..
        } => (theta, rotary_fraction, basis),
        PositionPolicy::MRope {
            basis: RotaryFrequencyBasis::HeadWidth,
            ..
        } => {
            return Err(refuse(
                "multi-axis rotary over the head width has no defined section mapping".into(),
            ))
        }
    };
    let theta = if layer_forced_global(layer) {
        arch.config().rope_base
    } else {
        theta
    };
    let divisor = effective_rope_position_divisor_for_layer(arch, layer);
    let scaling = effective_rope_freq_scaling(arch);
    match basis {
        RotaryFrequencyBasis::RotaryWidth => {
            Ok(rope_freq_plan(head_dim, fraction, theta, divisor, scaling))
        }
        RotaryFrequencyBasis::HeadWidth => {
            if !matches!(scaling, RopeFreqScaling::None) {
                return Err(refuse(
                    "a proportional rotary cannot be combined with llama3 or YaRN frequency \
                     scaling"
                        .into(),
                ));
            }
            Ok(rope_freq_plan_proportional(head_dim, fraction, theta)
                .with_position_divisor(divisor))
        }
    }
}
