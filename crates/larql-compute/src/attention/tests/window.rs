//! The declared window reaches every entry point, on a prompt it binds for.

use super::{max_abs_diff, Model, SEQ, WINDOW};

/// Moving only the tokens a sliding layer cannot see must leave its final
/// position untouched, and must move a full layer's.
#[test]
fn every_entry_point_honours_the_window_past_its_width() {
    let model = Model::narrow_window();
    let base = model.hidden();
    let mut moved = base.clone();
    moved
        .slice_mut(ndarray::s![..SEQ - WINDOW, ..])
        .mapv_inplace(|x| -2.0 * x + 0.5);

    let sliding = model.layer_where(true);
    for ((name, _, a), (_, _, b)) in model
        .final_rows(&base, sliding)
        .into_iter()
        .zip(model.final_rows(&moved, sliding))
    {
        let diff = max_abs_diff(&a, &b);
        assert!(
            diff < 1e-5,
            "{name}: attended past the window (moved {diff})"
        );
    }

    let full = model.layer_where(false);
    for ((name, _, a), (_, _, b)) in model
        .final_rows(&base, full)
        .into_iter()
        .zip(model.final_rows(&moved, full))
    {
        let diff = max_abs_diff(&a, &b);
        assert!(diff > 1e-4, "{name}: a full layer ignored early tokens");
    }
}

/// Not only the final query: every prefill row and the K/V handed to decode.
#[test]
fn windowed_prefill_matches_the_block_at_every_position() {
    let model = Model::narrow_window();
    let view = larql_models::WeightsView::dense(&model.weights);
    let h = model.hidden();
    for layer in 0..model.weights.num_layers {
        let (out, k, v) =
            crate::attention::run_attention_with_kv_backend(view, &h, layer, None, None).unwrap();
        let (want, _, _, want_k, want_v) =
            crate::attention::run_attention_block_with_kv_out(view, &h, layer, false, None)
                .unwrap();
        for (got, want) in [(&out, &want), (&k, &want_k), (&v, &want_v)] {
            for (a, b) in got.iter().zip(want.iter()) {
                assert!((a - b).abs() < 1e-4, "layer {layer}: {a} vs {b}");
            }
        }
    }
}
