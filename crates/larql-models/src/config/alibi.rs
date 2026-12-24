//! ALiBi: a score bias in place of a positional encoding.
//!
//! `score[h][i][j] = qk[h][i][j] - slope[h] * (i - j)`. Nothing is rotated
//! and nothing is added at the input; each head discounts distance at its
//! own fixed rate. The rates are a function of the head count alone, so no
//! operand carries them and no config key states them.

/// The exponent the reference spreads over a power-of-two head count: the
/// last such head discounts at `2^-8` per position.
const SLOPE_EXPONENT_SPAN: f64 = 8.0;

/// Head `head`'s discount per position, of `heads`.
///
/// Transcribed from `transformers.models.bloom.modeling_bloom.
/// build_alibi_tensor`. Over the largest power of two `p <= heads` the
/// slopes are the geometric series `2^(-8/p), 2^(-16/p), …`. The heads past
/// `p` take every OTHER term, from the first, of the series `2p` heads
/// would have — so a count that is not a power of two is not one series
/// with a different ratio.
///
/// `None` for a head the count does not have.
pub fn alibi_slope(head: usize, heads: usize) -> Option<f64> {
    if head >= heads {
        return None;
    }
    let power = 1usize << heads.ilog2();
    let (series, term) = match head.checked_sub(power) {
        None => (power as f64, head + 1),
        Some(extra) => (2.0 * power as f64, 2 * extra + 1),
    };
    Some((-SLOPE_EXPONENT_SPAN * term as f64 / series).exp2())
}

#[cfg(test)]
mod tests {
    use super::alibi_slope;

    /// `build_alibi_tensor`'s own slopes, as negated base-2 exponents.
    #[test]
    fn slopes_are_the_references_for_any_head_count() {
        let cases: [(usize, &[f64]); 6] = [
            (1, &[8.0]),
            (2, &[4.0, 8.0]),
            (3, &[4.0, 8.0, 2.0]),
            (6, &[2.0, 4.0, 6.0, 8.0, 1.0, 3.0]),
            (8, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
            (
                12,
                &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 0.5, 1.5, 2.5, 3.5],
            ),
        ];
        for (heads, exponents) in cases {
            assert_eq!(exponents.len(), heads);
            for (head, exponent) in exponents.iter().enumerate() {
                let slope = alibi_slope(head, heads).unwrap();
                assert!(
                    (slope - (-exponent).exp2()).abs() < 1e-15,
                    "{head} of {heads}"
                );
            }
        }
    }

    #[test]
    fn a_head_that_does_not_exist_has_no_slope() {
        assert_eq!(alibi_slope(4, 4), None);
        assert_eq!(alibi_slope(0, 0), None);
    }
}
