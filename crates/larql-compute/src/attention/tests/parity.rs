//! Per-family facts that have each gone missing from one path or another.

use super::{assert_all_match_block, max_abs_diff, Model};

#[test]
fn all_entry_points_match_the_block_under_a_binding_window() {
    assert_all_match_block(&Model::narrow_window());
}

#[test]
fn all_entry_points_apply_attention_sinks() {
    let json = || {
        serde_json::json!({
            "model_type": "gpt_oss",
            "rope_theta": 150000.0,
            "sliding_window": super::WINDOW,
            "layer_types": [
                "sliding_attention", "full_attention", "sliding_attention",
                "full_attention", "sliding_attention", "full_attention"
            ],
        })
    };
    // Large against the fixture's near-zero logits, so a dropped sink moves
    // the output well past the packed tolerance.
    let with_sinks = Model::new(json(), |w| {
        for layer in 0..w.num_layers {
            let key = w.arch.attn_sinks_key(layer).expect("family has sinks");
            let sinks = (0..w.num_q_heads).map(|h| 3.0 + h as f32).collect();
            w.vectors.insert(key, sinks);
        }
    });
    assert_all_match_block(&with_sinks);

    let without = Model::new(json(), |_| {});
    let h = with_sinks.hidden();
    for ((name, _, a), (_, _, b)) in with_sinks
        .final_rows(&h, 0)
        .into_iter()
        .zip(without.final_rows(&h, 0))
    {
        let diff = max_abs_diff(&a, &b);
        assert!(
            diff > super::PACKED_TOL,
            "{name}: sinks changed nothing ({diff})"
        );
    }
}

/// OLMo2 normalises the whole Q and K projection. With unequal query and K/V
/// head counts and a weight that varies along it, a per-head reduction is
/// wrong in both the denominator and the weight it applies.
#[test]
fn all_entry_points_apply_a_full_projection_qk_norm() {
    let model = Model::new(
        serde_json::json!({
            "model_type": "olmo2",
            "rope_theta": 10000.0,
            "rms_norm_eps": 1e-6,
        }),
        |w| {
            let weight = |heads: usize, head_dim: usize| -> Vec<f32> {
                (0..heads * head_dim)
                    .map(|i| 0.25 + (i / head_dim) as f32)
                    .collect()
            };
            for layer in 0..w.num_layers {
                let q = w.arch.attn_q_norm_key(layer).expect("family has QK norm");
                let k = w.arch.attn_k_norm_key(layer).expect("family has QK norm");
                let (nq, nkv, hd) = (w.num_q_heads, w.num_kv_heads, w.head_dim);
                w.vectors.insert(q, weight(nq, hd));
                w.vectors.insert(k, weight(nkv, hd));
            }
        },
    );
    assert_all_match_block(&model);
}

#[test]
fn a_position_scheme_no_path_implements_is_refused() {
    let model = Model::new(
        serde_json::json!({"model_type": "llama", "d_rel": 16, "rel_extent": 1024}),
        |_| {},
    );
    let view = larql_models::WeightsView::dense(&model.weights);
    let h = model.hidden();
    assert!(crate::attention::run_attention_block(view, &h, 0, false).is_none());
    assert!(crate::attention::run_attention_with_kv_backend(view, &h, 0, None, None).is_none());
}
