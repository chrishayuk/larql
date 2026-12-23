//! Forward-pass math helpers.
//!
//! The leaf helpers (`dot_proj`, `softmax`, `add_bias`) carry no arch
//! coupling. [`apply_norm`] picks RMSNorm vs LayerNorm based on
//! `arch.norm_type()` then dispatches through
//! [`crate::residual`]'s env-aware `*_for_arch` wrappers — Step 2e
//! pulled it down once `forward_overrides` followed.

use crate::residual::{layer_norm_for_arch, rms_norm_for_arch};
use larql_models::{ModelWeights, NormType};
use ndarray::Array2;

/// Apply the appropriate norm (RMSNorm or LayerNorm) based on
/// architecture. Looks up the weight (and bias for LayerNorm) by key
/// in `weights.vectors`; passes through to the env-aware `*_for_arch`
/// wrappers in [`crate::residual`].
///
/// # Panics
///
/// If `weight_key` is absent. The architecture named it, so running the norm
/// without its weight would compute a different model and say nothing. This is
/// the backstop: `ModelWeights::require_declared_norms` reports the same fault
/// as an error at load.
pub fn apply_norm(
    weights: &ModelWeights,
    x: &Array2<f32>,
    weight_key: &str,
    norm_offset: f32,
) -> Array2<f32> {
    let weight = weights.vectors.get(weight_key).unwrap_or_else(|| {
        panic!(
            "norm weight `{weight_key}` is missing: the {} architecture names it but the loaded \
             weights do not contain it",
            weights.arch.family()
        )
    });
    match weights.arch.norm_type() {
        NormType::LayerNorm => {
            let bias_key = weight_key.replace(".weight", ".bias");
            layer_norm_for_arch(
                x,
                Some(weight),
                weights.vectors.get(&bias_key),
                &*weights.arch,
            )
        }
        _ => rms_norm_for_arch(x, Some(weight), norm_offset, &*weights.arch),
    }
}

/// Compute `x @ w.T` via BLAS.
pub fn dot_proj(
    x: &ndarray::ArrayBase<impl ndarray::Data<Elem = f32>, ndarray::Ix2>,
    w: &ndarray::ArrayBase<impl ndarray::Data<Elem = f32>, ndarray::Ix2>,
) -> Array2<f32> {
    x.dot(&w.t())
}

/// Numerically-stable softmax. Returns an empty vec for empty input.
pub fn softmax(logits: &[f32]) -> Vec<f32> {
    if logits.is_empty() {
        return vec![];
    }
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|&x| (x - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    exps.iter().map(|&x| x / sum).collect()
}

/// Add a 1D bias vector to each row of a 2D matrix.
///
/// # Panics
/// If the bias is not one value per column. Adding the part that fits would
/// bias some outputs and not others, with nothing to show for it.
pub fn add_bias(x: &mut Array2<f32>, bias: &[f32]) {
    let cols = x.shape()[1];
    assert_eq!(
        bias.len(),
        cols,
        "bias has {} values for {cols} output columns; the checkpoint's bias tensor does not \
         match its weight",
        bias.len()
    );
    for mut row in x.rows_mut() {
        for (out, b) in row.iter_mut().zip(bias) {
            *out += b;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use larql_models::test_fixtures::make_test_weights;

    // ── apply_norm ────────────────────────────────────────────────────────────

    #[test]
    fn apply_norm_output_shape_matches_input() {
        let weights = make_test_weights();
        let x = Array2::from_elem((2, weights.hidden_size), 0.5f32);
        let norm_key = weights.arch.input_layernorm_key(0);
        let out = apply_norm(&weights, &x, &norm_key, 0.0);
        assert_eq!(out.shape(), x.shape());
    }

    #[test]
    fn apply_norm_output_is_finite() {
        let weights = make_test_weights();
        let x = Array2::from_elem((1, weights.hidden_size), 1.0f32);
        let norm_key = weights.arch.input_layernorm_key(0);
        let out = apply_norm(&weights, &x, &norm_key, 0.0);
        assert!(
            out.iter().all(|v| v.is_finite()),
            "apply_norm produced non-finite values"
        );
    }

    #[test]
    fn apply_norm_with_offset_differs_from_without() {
        let weights = make_test_weights();
        let x = Array2::from_elem((1, weights.hidden_size), 1.0f32);
        let norm_key = weights.arch.input_layernorm_key(0);
        let out0 = apply_norm(&weights, &x, &norm_key, 0.0);
        let out1 = apply_norm(&weights, &x, &norm_key, 1.0);
        // offset=1.0 means weight = 1 + learned; result should differ
        assert_ne!(
            out0, out1,
            "different offsets should produce different norms"
        );
    }

    #[test]
    #[should_panic(expected = "is missing")]
    fn apply_norm_refuses_a_named_norm_that_is_not_loaded() {
        let mut weights = make_test_weights();
        let x = Array2::from_elem((1, weights.hidden_size), 1.0f32);
        let norm_key = weights.arch.input_layernorm_key(0);
        weights.vectors.remove(&norm_key);
        apply_norm(&weights, &x, &norm_key, 0.0);
    }

    // ── dot_proj ──────────────────────────────────────────────────────────────

    #[test]
    fn dot_proj_shape() {
        let x = Array2::<f32>::from_elem((3, 4), 1.0);
        let w = Array2::<f32>::from_elem((5, 4), 1.0);
        let out = dot_proj(&x, &w);
        assert_eq!(out.shape(), &[3, 5]);
    }

    #[test]
    fn dot_proj_identity_weight() {
        // x @ I^T = x when w is identity
        let x = Array2::from_shape_vec((2, 3), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let w = Array2::eye(3);
        let out = dot_proj(&x, &w);
        for i in 0..2 {
            for j in 0..3 {
                assert!((out[[i, j]] - x[[i, j]]).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn dot_proj_values_correct() {
        // [1,2] @ [[3],[4]]^T = [1*3+2*4] = [11]
        let x = Array2::from_shape_vec((1, 2), vec![1.0f32, 2.0]).unwrap();
        let w = Array2::from_shape_vec((1, 2), vec![3.0f32, 4.0]).unwrap();
        let out = dot_proj(&x, &w);
        assert_eq!(out.shape(), &[1, 1]);
        assert!((out[[0, 0]] - 11.0).abs() < 1e-5);
    }

    // ── softmax ──────────────────────────────────────────────────────────────

    #[test]
    fn softmax_empty_returns_empty() {
        assert!(softmax(&[]).is_empty());
    }

    #[test]
    fn softmax_sums_to_one() {
        let out = softmax(&[1.0, 2.0, 3.0, 4.0]);
        let sum: f32 = out.iter().sum();
        assert!(
            (sum - 1.0).abs() < 1e-5,
            "softmax sum should be 1, got {sum}"
        );
    }

    #[test]
    fn softmax_largest_gets_highest_probability() {
        let out = softmax(&[0.5, 0.1, 2.0, 0.3]);
        let argmax = out
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
            .map(|(i, _)| i)
            .unwrap();
        assert_eq!(argmax, 2, "softmax argmax should match input argmax");
    }

    #[test]
    fn softmax_numerically_stable_at_large_magnitudes() {
        // Without the max-subtraction trick, exp(1000) overflows. Pin
        // that the stabilisation actually works.
        let out = softmax(&[1000.0, 1001.0, 999.0]);
        assert!(out.iter().all(|v| v.is_finite()));
        let sum: f32 = out.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
    }

    #[test]
    fn softmax_uniform_input_produces_uniform_output() {
        let out = softmax(&[2.5, 2.5, 2.5, 2.5]);
        for v in &out {
            assert!((v - 0.25).abs() < 1e-6);
        }
    }

    // ── add_bias ──────────────────────────────────────────────────────────────

    #[test]
    fn add_bias_all_rows_updated() {
        let mut x = Array2::from_elem((3, 4), 1.0f32);
        let bias = vec![0.1f32, 0.2, 0.3, 0.4];
        add_bias(&mut x, &bias);
        for row in x.rows() {
            for (j, v) in row.iter().enumerate() {
                assert!(
                    (v - (1.0 + bias[j])).abs() < 1e-6,
                    "row val wrong at col {j}"
                );
            }
        }
    }

    /// A bias of the wrong length is refused both ways round. Until 2026-12 the
    /// part that fitted was added and the rest ignored.
    #[test]
    fn add_bias_refuses_a_bias_of_the_wrong_length() {
        for len in [2, 5] {
            let outcome = std::panic::catch_unwind(|| {
                add_bias(&mut Array2::from_elem((2, 4), 0.0f32), &vec![1.0; len]);
            });
            assert!(outcome.is_err(), "{len} bias values for 4 columns");
        }
    }

    #[test]
    fn add_bias_zero_bias_is_noop() {
        let orig = Array2::from_elem((2, 3), 5.0f32);
        let mut x = orig.clone();
        add_bias(&mut x, &[0.0, 0.0, 0.0]);
        assert_eq!(x, orig);
    }
}
