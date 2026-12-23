//! Host-side length checks for the quantised matvec entry points.
//!
//! The kernels index by shape alone, so an operand shorter than its declared
//! shape is read past its end on the GPU, without an error.

use larql_compute::QuantFormat;

/// Whether `weights` holds `rows` rows of `cols` values stored as `format`.
///
/// Longer is accepted: callers pass slices that run on into the next tensor.
/// A `cols` that is not a whole number of blocks is refused, since the kernels
/// step through rows by whole blocks and would drop the remainder.
pub(super) fn weights_cover(format: QuantFormat, weights: &[u8], rows: usize, cols: usize) -> bool {
    let Some((block, block_bytes)) = format.packed_block_layout() else {
        return false;
    };
    cols.is_multiple_of(block)
        && rows
            .checked_mul(cols / block)
            .and_then(|blocks| blocks.checked_mul(block_bytes))
            .is_some_and(|need| weights.len() >= need)
}

/// Whether `x` is exactly `positions` rows of `cols` values.
pub(super) fn is_batch_of(x: &[f32], positions: usize, cols: usize) -> bool {
    positions.checked_mul(cols) == Some(x.len())
}

/// Whether `q8_x` and its per-block scales are one Q8 vector of `cols` values.
pub(super) fn is_q8_vector(q8_x: &[i8], q8_scales: &[f32], cols: usize) -> bool {
    q8_x.len() == cols
        && q8_scales.len() >= cols.div_ceil(larql_models::quant::ggml::LEGACY_BLOCK_ELEMS)
}

#[cfg(test)]
mod tests;
