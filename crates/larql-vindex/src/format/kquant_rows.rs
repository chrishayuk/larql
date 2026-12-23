//! Decode a k-quant matrix whose rows were padded when it was written.
//!
//! The k-quant writers pad every ROW to a super-block boundary, so a
//! matrix 2880 wide is stored 3072 wide. Reading the store as one flat run
//! of `rows * cols` values decodes row 0 correctly and every later row at a
//! drifting offset, and nothing notices, because the store is long enough.
//! The two layouts are identical when `cols` is a whole number of blocks,
//! which is why most models hide the difference.

use crate::error::VindexError;
use crate::quant::registry::QuantFormatInfo;
use larql_models::quant::ggml::k_quant_padded_cols;

/// `rows * cols` values of `bytes`, row-major, padding removed.
///
/// The store's length says which layout it has: every row padded (what the
/// writers produce), or, from before they did, the matrix padded once at
/// the end. Any other length is refused: it is neither, and a guess
/// between them would misalign rows silently.
pub(crate) fn dequantize_matrix(
    format: &QuantFormatInfo,
    bytes: &[u8],
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>, VindexError> {
    let too_large = || {
        VindexError::Parse(format!(
            "a {rows}x{cols} matrix is larger than this host can address"
        ))
    };
    let values = rows.checked_mul(cols).ok_or_else(too_large)?;
    let stored_cols = k_quant_padded_cols(cols);
    let stored = rows.checked_mul(stored_cols).ok_or_else(too_large)?;
    let decode = |elements| {
        (format.dequantize)(bytes, elements).map_err(|e| VindexError::Parse(e.to_string()))
    };

    let len_of = |elements| format.bytes_per_row(elements);
    if Some(bytes.len()) == len_of(stored) {
        let mut out = decode(stored)?;
        if stored_cols != cols {
            for row in 1..rows {
                out.copy_within(row * stored_cols..row * stored_cols + cols, row * cols);
            }
            out.truncate(values);
        }
        return Ok(out);
    }
    let flat = k_quant_padded_cols(values);
    if Some(bytes.len()) == len_of(flat) {
        let mut out = decode(flat)?;
        out.truncate(values);
        return Ok(out);
    }
    Err(VindexError::Parse(format!(
        "{} bytes do not hold a {rows}x{cols} {} matrix ({} expected)",
        bytes.len(),
        format.tag,
        len_of(stored).unwrap_or(0),
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use larql_compute::cpu::ops::q4_common::quantize_q4_k;
    use larql_models::quant::ggml::K_QUANT_BLOCK_ELEMS;

    /// Not a whole number of super-blocks.
    const COLS: usize = K_QUANT_BLOCK_ELEMS + 40;
    const ROWS: usize = 3;
    /// Far below the difference between two rows of [`matrix`].
    const TOLERANCE: f32 = 0.2;

    /// Each row a ramp around its own level, so a misaligned row reads wrong.
    fn matrix() -> Vec<f32> {
        (0..ROWS * COLS)
            .map(|i| (i / COLS) as f32 * 4.0 + (i % COLS) as f32 / COLS as f32)
            .collect()
    }

    fn q4k() -> &'static QuantFormatInfo {
        crate::quant::registry::lookup("Q4_K").unwrap()
    }

    fn assert_close(got: &[f32]) {
        assert_eq!(got.len(), ROWS * COLS);
        for (i, (got, want)) in got.iter().zip(matrix()).enumerate() {
            assert!((got - want).abs() < TOLERANCE, "value {i}: {got} vs {want}");
        }
    }

    #[test]
    fn a_row_padded_store_reads_back_row_by_row() {
        let mut padded = Vec::new();
        for row in matrix().chunks(COLS) {
            padded.extend_from_slice(row);
            padded.resize(k_quant_padded_cols(padded.len()), 0.0);
        }
        let bytes = quantize_q4_k(&padded);
        assert_close(&dequantize_matrix(q4k(), &bytes, ROWS, COLS).unwrap());
    }

    #[test]
    fn a_store_padded_once_at_the_end_still_reads() {
        let mut padded = matrix();
        padded.resize(k_quant_padded_cols(padded.len()), 0.0);
        let bytes = quantize_q4_k(&padded);
        assert_close(&dequantize_matrix(q4k(), &bytes, ROWS, COLS).unwrap());
    }

    #[test]
    fn any_other_length_and_an_unaddressable_shape_are_refused() {
        let bytes = quantize_q4_k(&vec![0.0; K_QUANT_BLOCK_ELEMS]);
        let err = dequantize_matrix(q4k(), &bytes, ROWS, COLS).unwrap_err();
        assert!(err.to_string().contains("3x296 Q4_K matrix"), "{err}");
        for (rows, cols) in [(usize::MAX, 2), (usize::MAX / 4, 3)] {
            let err = dequantize_matrix(q4k(), &bytes, rows, cols).unwrap_err();
            assert!(err.to_string().contains("larger than"), "{err}");
        }
    }
}
