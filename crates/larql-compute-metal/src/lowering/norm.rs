//! One norm operand, and its encoders for one position and for a block.
//!
//! Every norm site of a plan — before and after each branch, and before
//! the head — carries the same five facts, so they travel as one value
//! rather than as a weight here and an epsilon on some shape struct: a
//! site that read its neighbour's epsilon, or assumed RMS because the
//! kernel it used to call is RMS, is a different model with plausible
//! output.

use crate::MetalBackend;
use metal::{Buffer, ComputeCommandEncoderRef};

use super::{set_f32, set_u32};

/// Which normalisation a site computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoweredNormKind {
    /// `x / sqrt(mean(x²) + eps)`.
    Rms,
    /// `(x - mean(x)) / sqrt(var(x) + eps)`, population variance.
    LayerNorm,
}

/// One norm op's operands, straight off the plan's `NormOp`.
#[derive(Clone, Copy)]
pub struct LoweredNorm<'a> {
    pub kind: LoweredNormKind,
    /// The gain (f32, one per element).
    pub weight: &'a Buffer,
    /// Added after the gain. `None` = the op is absent.
    pub bias: Option<&'a Buffer>,
    /// Inside the square root, for either kind.
    pub eps: f32,
    /// Centred-norm convention: the gain is `weight + weight_offset`.
    pub weight_offset: f32,
}

impl<'a> LoweredNorm<'a> {
    /// A bias-free RMS norm.
    pub fn rms(weight: &'a Buffer, eps: f32, weight_offset: f32) -> Self {
        Self {
            kind: LoweredNormKind::Rms,
            weight,
            bias: None,
            eps,
            weight_offset,
        }
    }

    /// Whether this is the bias-free RMS norm a shared-reduction kernel
    /// (`rms_norm_multi3`) can compute.
    pub(super) fn is_plain_rms(&self) -> bool {
        self.kind == LoweredNormKind::Rms && self.bias.is_none()
    }
}

impl MetalBackend {
    /// Encode `out = norm(x)` for one position of `len` floats.
    ///
    /// RMS dispatches `rms_norm`. LayerNorm is a one-row
    /// [`Self::encode_norm_rows`], so a verify block and greedy decode run
    /// one kernel and cannot differ in the last bit.
    pub fn encode_norm(
        &self,
        enc: &ComputeCommandEncoderRef,
        norm: &LoweredNorm<'_>,
        x: &Buffer,
        out: &Buffer,
        len: usize,
    ) {
        match norm.kind {
            LoweredNormKind::Rms => {
                crate::stages::input_norm::encode_f32(
                    enc,
                    &self.norms.rms_norm_pipeline,
                    x,
                    0,
                    norm.weight,
                    out,
                    0,
                    len,
                    norm.eps,
                    norm.weight_offset,
                );
                if let Some(bias) = norm.bias {
                    self.encode_bias_add(enc, out, 0, bias, len);
                }
            }
            LoweredNormKind::LayerNorm => {
                self.encode_layer_norm_rows(enc, norm, x, out, len, 1);
            }
        }
    }

    /// VERIFY-N: [`Self::encode_norm`] over `rows` positions, `[rows, len]`
    /// in and out, one threadgroup per row.
    pub fn encode_norm_rows(
        &self,
        enc: &ComputeCommandEncoderRef,
        norm: &LoweredNorm<'_>,
        x: &Buffer,
        out: &Buffer,
        len: usize,
        rows: usize,
    ) {
        match norm.kind {
            LoweredNormKind::Rms => {
                self.encode_rms_norm_rows(
                    enc,
                    x,
                    0,
                    norm.weight,
                    out,
                    0,
                    len,
                    rows,
                    norm.eps,
                    norm.weight_offset,
                );
                if let Some(bias) = norm.bias {
                    self.encode_bias_add_rows(enc, out, bias, len, rows);
                }
            }
            LoweredNormKind::LayerNorm => {
                self.encode_layer_norm_rows(enc, norm, x, out, len, rows);
            }
        }
    }

    /// Encode a branch's pre-norm of `x` and return what the branch then
    /// reads: `normed`, or `x` itself when the plan carries no pre-norm.
    pub(super) fn encode_pre_norm<'b>(
        &self,
        enc: &ComputeCommandEncoderRef,
        norm: Option<&LoweredNorm<'_>>,
        x: &'b Buffer,
        normed: &'b Buffer,
        len: usize,
    ) -> &'b Buffer {
        let Some(norm) = norm else {
            return x;
        };
        self.encode_norm(enc, norm, x, normed, len);
        normed
    }

    /// VERIFY-N: [`Self::encode_pre_norm`] over `rows` positions.
    pub(super) fn encode_pre_norm_rows<'b>(
        &self,
        enc: &ComputeCommandEncoderRef,
        norm: Option<&LoweredNorm<'_>>,
        x: &'b Buffer,
        normed: &'b Buffer,
        len: usize,
        rows: usize,
    ) -> &'b Buffer {
        let Some(norm) = norm else {
            return x;
        };
        self.encode_norm_rows(enc, norm, x, normed, len, rows);
        normed
    }

    /// The cooperative LayerNorm, one threadgroup per row.
    fn encode_layer_norm_rows(
        &self,
        enc: &ComputeCommandEncoderRef,
        norm: &LoweredNorm<'_>,
        x: &Buffer,
        out: &Buffer,
        len: usize,
        rows: usize,
    ) {
        enc.set_compute_pipeline_state(&self.norms.layer_norm_rows_pipeline);
        enc.set_buffer(0, Some(x), 0);
        enc.set_buffer(1, Some(norm.weight), 0);
        // Metal requires slot 2 bound even when `has_bias` is 0; the gain
        // is a live buffer of the same length and is then never read there.
        enc.set_buffer(2, Some(norm.bias.unwrap_or(norm.weight)), 0);
        enc.set_buffer(3, Some(out), 0);
        set_u32(enc, 4, len as u32);
        set_f32(enc, 5, norm.eps);
        set_f32(enc, 6, norm.weight_offset);
        set_u32(enc, 7, u32::from(norm.bias.is_some()));
        enc.dispatch_thread_groups(
            metal::MTLSize::new(rows as u64, 1, 1),
            metal::MTLSize::new(
                crate::kernels::DISPATCH_TG_MAX_THREADS.min(len as u64),
                1,
                1,
            ),
        );
    }

    /// Encode `x[row][i] += bias[i]` over a `[rows, len]` block, in place.
    pub fn encode_bias_add_rows(
        &self,
        enc: &ComputeCommandEncoderRef,
        x: &Buffer,
        bias: &Buffer,
        len: usize,
        rows: usize,
    ) {
        for row in 0..rows {
            let offset = (row * len * std::mem::size_of::<f32>()) as u64;
            self.encode_bias_add(enc, x, offset, bias, len);
        }
    }
}
