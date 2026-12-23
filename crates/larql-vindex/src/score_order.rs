//! Ordering scores best-first when some of them may be NaN.
//!
//! A NaN reaches the scoring paths from the model's own weights or from a
//! query, so it is input, not a broken invariant. `partial_cmp().unwrap()`
//! panics on it, and treating it as equal to everything is not a total order,
//! which the standard sorts are also allowed to panic on.

use std::cmp::Ordering;

/// Larger score first; NaN after every number.
pub(crate) fn descending(a: f32, b: f32) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (false, false) => b.total_cmp(&a),
        (a_nan, b_nan) => a_nan.cmp(&b_nan),
    }
}

/// [`descending`] by magnitude.
pub(crate) fn descending_abs(a: f32, b: f32) -> Ordering {
    descending(a.abs(), b.abs())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_descend_and_nan_comes_last() {
        let mut scores = [1.0, f32::NAN, 3.0, f32::NEG_INFINITY, -2.0, -f32::NAN];
        scores.sort_unstable_by(|a, b| descending(*a, *b));
        assert_eq!(&scores[..4], &[3.0, 1.0, -2.0, f32::NEG_INFINITY]);
        assert!(scores[4].is_nan() && scores[5].is_nan());
    }

    #[test]
    fn magnitude_order_ignores_sign() {
        let mut scores = [1.0, -4.0, f32::NAN, 2.0];
        scores.sort_unstable_by(|a, b| descending_abs(*a, *b));
        assert_eq!(&scores[..3], &[-4.0, 2.0, 1.0]);
    }
}
