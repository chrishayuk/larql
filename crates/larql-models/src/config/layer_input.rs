//! A per-token input stream computed ahead of the stack, one slice per layer.

use serde::{Deserialize, Serialize};

use super::Activation;

/// How the stream is built from a token, and how a layer consumes its slice.
///
/// `slice_i = combine_scale · (lookup_scale · table[token]_i
///            + norm(projection_scale · project(embedding))_i)`
///
/// and, after layer `i`'s FFN residual and before its layer scale,
///
/// `h += post_norm(out · (activation(gate · h) ⊙ slice_i))`.
///
/// Every scale is stated rather than derived where it is used: the two
/// published implementations disagree about `projection_scale`, which
/// changes the norm's effective epsilon.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LayerInputStream {
    /// Width of one layer's slice.
    pub width: usize,
    /// Multiplies a row of the per-token table.
    pub lookup_scale: f64,
    /// Multiplies the projected embedding, ahead of its norm.
    pub projection_scale: f64,
    /// Epsilon of the norm over each projected slice.
    pub norm_eps: f64,
    /// Multiplies the sum of the two halves.
    pub combine_scale: f64,
    /// Applied to the gate's projection of the residual.
    pub activation: Activation,
}
