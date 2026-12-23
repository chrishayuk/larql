//! Every CPU attention entry point must run the same layer.
//!
//! The entry points differ in batching and in where their projections come
//! from, never in the operator, so each test drives all of them.

mod parity;
mod rope_policy;
mod window;

use larql_models::test_fixtures::make_test_q4k_weights_rope_scaled;
use larql_models::{detect_from_json, ModelWeights, WeightsView};
use ndarray::{s, Array2};

use super::decode::{
    run_attention_block_decode_step_backend, run_attention_block_decode_step_q4k_direct,
    run_attention_block_decode_step_q4k_direct_inplace,
};
use super::gpu::{run_attention_block_gpu, run_attention_with_kv_backend};
use super::SharedKV;
use crate::cpu::ops::q4_common::dequantize_q4_k;
use crate::kquant_forward::attention_decode_step_native;
use crate::kv_dispatch::KvDispatch;
use crate::kv_index::KvIndex;
use crate::test_fixtures::{make_q4k_fixture_index, Q4kFixtureIndex};
use crate::CpuBackend;

pub(super) const WINDOW: usize = 4;
/// Longer than the window by enough that a prompt-long span is excluded.
pub(super) const SEQ: usize = 12;

/// Which weights an entry point projects with. Packed kernels may also
/// quantise the activation, so they get a looser comparison.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum Projection {
    Dense,
    Packed,
}

pub(super) struct Model {
    pub weights: ModelWeights,
    pub index: Q4kFixtureIndex,
}

impl Model {
    /// The Q4_K fixture's tensors under the architecture `json` describes.
    /// Its geometry (4 query heads, 2 K/V heads) is filled in here. The dense
    /// attention tensors are the packed ones decoded, so packed and dense
    /// entry points project with the same matrix.
    pub fn new(mut json: serde_json::Value, edit: impl FnOnce(&mut ModelWeights)) -> Self {
        let mut weights = make_test_q4k_weights_rope_scaled();
        let fields = json.as_object_mut().expect("arch json is an object");
        for (key, value) in [
            ("hidden_size", weights.hidden_size),
            ("num_hidden_layers", weights.num_layers),
            ("intermediate_size", weights.intermediate_size),
            ("head_dim", weights.head_dim),
            ("num_attention_heads", weights.num_q_heads),
            ("num_key_value_heads", weights.num_kv_heads),
            ("vocab_size", weights.vocab_size),
        ] {
            fields.insert(key.into(), value.into());
        }
        weights.arch = detect_from_json(&json);
        edit(&mut weights);
        let index = make_q4k_fixture_index(&weights);
        for layer in 0..weights.num_layers {
            let arch = &weights.arch;
            let keys = [
                arch.attn_q_key(layer),
                arch.attn_k_key(layer),
                arch.attn_v_key(layer),
                arch.attn_o_key(layer),
            ];
            let packed = index
                .attn_kquant_layer_data(layer)
                .expect("layer is packed");
            for (key, (bytes, _)) in keys.into_iter().zip(packed) {
                let shape = weights.tensors[&key].dim();
                let values = dequantize_q4_k(bytes, shape.0 * shape.1);
                weights.tensors.insert(
                    key,
                    Array2::from_shape_vec(shape, values).unwrap().into_shared(),
                );
            }
        }
        Self { weights, index }
    }

    /// A family with a narrow window on layers 0-4 and a full layer 5.
    pub fn narrow_window() -> Self {
        Self::new(
            serde_json::json!({
                "model_type": "gemma3_text",
                "rope_theta": 10000.0,
                "sliding_window": WINDOW,
            }),
            |_| {},
        )
    }

    pub fn hidden(&self) -> Array2<f32> {
        Array2::from_shape_fn((SEQ, self.weights.hidden_size), |(r, c)| {
            ((r * 31 + c * 7) as f32 * 0.37).sin()
        })
    }

    pub fn layer_where(&self, sliding: bool) -> usize {
        (0..self.weights.num_layers)
            .find(|&l| self.weights.arch.is_sliding_window_layer(l) == sliding)
            .expect("fixture has both layer kinds")
    }

    /// Final-position post-attention state of `h` through every entry point.
    pub fn final_rows(
        &self,
        h: &Array2<f32>,
        layer: usize,
    ) -> Vec<(&'static str, Projection, Vec<f32>)> {
        use Projection::{Dense, Packed};
        let w = &self.weights;
        let view = WeightsView::dense(w);
        let idx = &self.index;
        let be = &CpuBackend;
        let last = h.nrows() - 1;
        let row = |a: &Array2<f32>| a.row(a.nrows() - 1).to_vec();
        let prompt = h.slice(s![..last, ..]).to_owned();
        let new = h.slice(s![last.., ..]).to_owned();
        let (_, k, v) = run_attention_with_kv_backend(view, &prompt, layer, None, None).unwrap();
        let kv: SharedKV = (k, v);
        let step = |index: Option<&dyn crate::KvIndex>| {
            let (_, mut handle) = be
                .attention_prefill(view, &prompt, layer, None, None)
                .unwrap();
            row(&be
                .attention_step(view, &new, &mut handle, layer, last, index)
                .unwrap())
        };
        let (mut k_buf, mut v_buf) = kv.clone();
        vec![
            (
                "prefill",
                Dense,
                row(&run_attention_with_kv_backend(view, h, layer, None, None)
                    .unwrap()
                    .0),
            ),
            (
                "prefill, packed",
                Packed,
                row(
                    &run_attention_with_kv_backend(view, h, layer, None, Some(idx))
                        .unwrap()
                        .0,
                ),
            ),
            (
                "block with backend projections",
                Dense,
                row(&run_attention_block_gpu(view, h, layer, false, Some(be))
                    .unwrap()
                    .0),
            ),
            (
                "block with backend projections, capturing",
                Dense,
                row(&run_attention_block_gpu(view, h, layer, true, None)
                    .unwrap()
                    .0),
            ),
            (
                "f32 decode step",
                Dense,
                row(&run_attention_block_decode_step_backend(
                    view,
                    &new,
                    layer,
                    Some(&kv),
                    last,
                    None,
                )
                .unwrap()
                .0),
            ),
            (
                "q4k-direct decode step",
                Packed,
                row(&run_attention_block_decode_step_q4k_direct(
                    w,
                    &new,
                    layer,
                    Some(&kv),
                    last,
                    be,
                    idx,
                )
                .unwrap()
                .0),
            ),
            (
                "q4k-direct in-place decode step",
                Packed,
                row(&run_attention_block_decode_step_q4k_direct_inplace(
                    w, &new, layer, &mut k_buf, &mut v_buf, last, last, be, idx,
                )
                .unwrap()),
            ),
            (
                "native decode step",
                Packed,
                row(
                    &attention_decode_step_native(w, idx, be, &new, layer, Some(&kv), last)
                        .unwrap()
                        .0,
                ),
            ),
            ("KvDispatch step", Dense, step(None)),
            ("KvDispatch step, packed", Packed, step(Some(idx))),
        ]
    }

    /// The reference: the recompute block's final row.
    pub fn block_row(&self, h: &Array2<f32>, layer: usize) -> Vec<f32> {
        let view = WeightsView::dense(&self.weights);
        let (out, _, _) = super::block::run_attention_block(view, h, layer, false).unwrap();
        out.row(out.nrows() - 1).to_vec()
    }
}

pub(super) fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

/// Dense entry points agree with the block up to accumulation order.
pub(super) const DENSE_TOL: f32 = 1e-4;
/// Packed ones may additionally carry the int8 activation error.
pub(super) const PACKED_TOL: f32 = 0.08;

/// Every entry point reproduces the block on every layer.
pub(super) fn assert_all_match_block(model: &Model) {
    let h = model.hidden();
    for layer in 0..model.weights.num_layers {
        let want = model.block_row(&h, layer);
        for (name, projection, got) in model.final_rows(&h, layer) {
            let tol = match projection {
                Projection::Dense => DENSE_TOL,
                Projection::Packed => PACKED_TOL,
            };
            let diff = max_abs_diff(&got, &want);
            assert!(
                diff < tol,
                "layer {layer}, {name}: differs from the block by {diff}"
            );
        }
    }
}
