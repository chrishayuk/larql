//! The emitter executes; these prove it executes exactly.

use super::*;
use crate::format::vindex3::represent::nvfp4_pack::{encode, PackLayout};
use larql_models::quant::half::f32_to_bf16;
use larql_models::quant::nvfp4::{dequantize_into, quantize};

mod emission;
mod lowering;
mod nvfp4;
mod publication;
mod reorder;

/// The reference the permutation is measured against: the converter's
/// reshape([K, r, D]) → transpose → flatten, written as the naive
/// triple loop. Independent of `head_perm` on purpose.
fn reference_tiled<T: Clone>(rows: &[T], key_heads: usize, v_per_k: usize, d: usize) -> Vec<T> {
    let mut out = Vec::with_capacity(rows.len());
    for a in 0..v_per_k {
        for b in 0..key_heads {
            for e in 0..d {
                out.push(rows[(b * v_per_k + a) * d + e].clone());
            }
        }
    }
    out
}

fn plan(
    source_shape: Vec<u64>,
    representation: RepresentationKind,
    target_type: u32,
    layout: Vec<LayoutTransform>,
    value: Vec<ValueTransform>,
    scale: Option<&str>,
) -> LoweredTensorPlan {
    LoweredTensorPlan::new(
        "src",
        "t.weight",
        representation,
        target_type,
        source_shape,
        layout,
        value,
        scale.map(str::to_string),
    )
    .unwrap()
}

fn f32_bytes(values: impl IntoIterator<Item = f32>) -> Vec<u8> {
    values.into_iter().flat_map(f32::to_le_bytes).collect()
}
