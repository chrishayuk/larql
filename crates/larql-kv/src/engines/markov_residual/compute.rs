//! Recomputing K/V from stored pre-layer residuals — the operation the
//! residual-stream engines exist to make cheap, plus the walk-KV selection
//! gates and diagnostics around it.
//!
//! Prefill and the decode step live in [`super::prefill`] and [`super::step`].

use larql_compute::{dot_proj_gpu, ComputeBackend, QuantFormat};
use larql_vindex::VectorIndex;
use ndarray::{s, Array2, ArrayBase, ArrayView1, Data, Ix2};
use std::cell::RefCell;
use std::cmp::Ordering;

use larql_compute::attention::rope::{apply_rope_plan, layer_rope_plan};
use larql_inference::forward::{add_bias, apply_norm};
use larql_inference::residual::{rms_norm_heads_no_weight, rms_norm_qk_for_arch};

#[derive(Clone, Copy)]
enum KvProjection {
    K,
    V,
}

#[derive(Clone)]
struct WalkKvSelection {
    select_layer: usize,
    top_k: usize,
    seq_len: usize,
    k_indices: Vec<Vec<usize>>,
    v_indices: Vec<Vec<usize>>,
}

thread_local! {
    static WALK_KV_SELECTION: RefCell<Option<WalkKvSelection>> = const { RefCell::new(None) };
    /// Per-thread override for `LARQL_MARKOV_*` env vars consulted by
    /// the walk-KV helpers below. Tests set entries here to exercise
    /// the env-gated branches without mutating the process-global env
    /// (which would race other parallel tests in the same crate that
    /// also call `recompute_kv`). Production code is unaffected — when
    /// the thread-local is empty the helpers fall through to
    /// `std::env::var`.
    static MARKOV_ENV_OVERRIDE: RefCell<std::collections::HashMap<&'static str, Option<String>>> =
        RefCell::new(std::collections::HashMap::new());
}

/// Read an env var subject to thread-local overrides (test-only escape
/// hatch — see `MARKOV_ENV_OVERRIDE`). An override of `Some(value)`
/// behaves like the env var being set to that value; `None` behaves
/// like the var being unset. With no override the helper delegates to
/// the real process env, so production callers see no change.
fn read_markov_env(key: &'static str) -> Option<String> {
    let overridden = MARKOV_ENV_OVERRIDE.with(|o| {
        o.borrow()
            .get(key)
            .map(|v| (true, v.clone()))
            .unwrap_or((false, None))
    });
    if overridden.0 {
        overridden.1
    } else {
        std::env::var(key).ok()
    }
}

#[cfg(test)]
pub(crate) fn set_markov_env_override(key: &'static str, value: Option<&str>) {
    MARKOV_ENV_OVERRIDE.with(|o| {
        o.borrow_mut().insert(key, value.map(|s| s.to_string()));
    });
}

#[cfg(test)]
pub(crate) fn clear_markov_env_overrides() {
    MARKOV_ENV_OVERRIDE.with(|o| o.borrow_mut().clear());
}

/// Recompute K/V from stored pre-layer residuals using `backend` for projection matmuls.
///
/// `index: Some(idx)` enables the Q4K-native fast path: per-row Q4K matvec
/// directly against the vindex's Q4K bytes, skipping the dequant-to-f32
/// step that's otherwise 8× the memory bandwidth. Quant-agnostic — the
/// backend's `quant_matvec` inspects the format byte and dispatches to
/// the right kernel (Q4K today; Q6K / future formats slot in
/// automatically). `None` keeps the f32 fallback for legacy callers.
pub fn recompute_kv(
    weights: larql_inference::WeightsView,
    h_stored: &Array2<f32>,
    layer: usize,
    abs_start: usize,
    backend: &dyn ComputeBackend,
    index: Option<&VectorIndex>,
) -> Option<(Array2<f32>, Array2<f32>)> {
    let arch = &*weights.arch;
    let head_dim = arch.head_dim_for_layer(layer);
    let num_kv = arch.num_kv_heads_for_layer(layer);
    let norm_offset = arch.norm_weight_offset();
    let qk_offset = arch.qk_norm_weight_offset();
    let qk_norm_off = if qk_offset != 0.0 {
        qk_offset
    } else {
        norm_offset
    };

    let h_norm = apply_norm(
        &weights,
        h_stored,
        &arch.input_layernorm_key(layer),
        norm_offset,
    );

    let kv_dim = num_kv * head_dim;
    let hidden = weights.hidden_size;
    let seq_len = h_norm.shape()[0];

    let walk_kv_top_k = markov_walk_kv_top_k(layer, kv_dim);
    let walk_kv_select_at = markov_walk_kv_select_at();
    let should_cache_selection = walk_kv_select_at
        .is_some_and(|select_layer| select_layer == layer)
        && markov_walk_kv_requested_top_k(kv_dim).is_some();

    if should_cache_selection {
        if let Some((w_k, w_v)) = attn_kv_projection_weights(weights, layer) {
            let top_k = markov_walk_kv_requested_top_k(kv_dim)?;
            cache_walk_kv_selection(layer, top_k, &h_norm, w_k, w_v);
        }
    }

    // Q4K-native path: per-row matvec on the vindex's raw Q4K bytes.
    // Saves the dequant-to-f32 cost (8× memory bandwidth) when the
    // backend supports Q4K matvec and the vindex has Q4K attn data.
    //
    // Disabled when the experimental walk-KV path is active: that path
    // intentionally replaces the projection matmul with row-wise top-K
    // projection against the f32 tensor rows below.
    let q4k_path = if walk_kv_top_k.is_none() && !markov_kv_force_f32_projection() {
        index
            .and_then(|idx| idx.attn_kquant_layer_data(layer))
            .filter(|_| backend.supports_quant(::larql_compute::QuantFormat::Q4_K))
    } else {
        None
    };

    let used_q4k_projection = q4k_path.is_some();
    let (mut k, mut v) = if let Some(attn_data) = q4k_path {
        // attn_data: [(Q, fmt), (K, fmt), (V, fmt), (O, fmt)]
        let (k_bytes, k_fmt) = attn_data[1];
        let (v_bytes, v_fmt) = attn_data[2];
        let k_format = parse_quant_format(k_fmt)?;
        let v_format = parse_quant_format(v_fmt)?;

        let mut k_out = Array2::<f32>::zeros((seq_len, kv_dim));
        let mut v_out = Array2::<f32>::zeros((seq_len, kv_dim));
        for row_idx in 0..seq_len {
            let x_row = h_norm.row(row_idx);
            let x_slice = x_row.as_slice()?;
            let k_row = backend.quant_matvec(k_format, k_bytes, x_slice, kv_dim, hidden)?;
            let v_row = backend.quant_matvec(v_format, v_bytes, x_slice, kv_dim, hidden)?;
            k_out
                .row_mut(row_idx)
                .iter_mut()
                .zip(k_row.iter())
                .for_each(|(o, &i)| *o = i);
            v_out
                .row_mut(row_idx)
                .iter_mut()
                .zip(v_row.iter())
                .for_each(|(o, &i)| *o = i);
        }
        (k_out, v_out)
    } else {
        // f32 fallback: read dequantised weights from `weights.tensors`.
        let (w_k, w_v) = attn_kv_projection_weights(weights, layer)?;
        let (k, v) = if let Some(top_k) = walk_kv_top_k {
            let cached = walk_kv_select_at
                .filter(|&select_layer| select_layer != layer)
                .and_then(|select_layer| {
                    let k = walk_project_cached_topk(
                        &h_norm,
                        w_k,
                        top_k,
                        select_layer,
                        KvProjection::K,
                    )?;
                    let v = walk_project_cached_topk(
                        &h_norm,
                        w_v,
                        top_k,
                        select_layer,
                        KvProjection::V,
                    )?;
                    Some((k, v))
                });
            let (k, v) = if let Some(pair) = cached {
                pair
            } else {
                (
                    walk_project_topk(&h_norm, w_k, top_k)?,
                    walk_project_topk(&h_norm, w_v, top_k)?,
                )
            };
            (k, v)
        } else {
            let k = dot_proj_gpu(&h_norm, w_k, Some(backend));
            let v = dot_proj_gpu(&h_norm, w_v, Some(backend));
            (k, v)
        };
        (k, v)
    };

    if markov_walk_kv_diag_enabled() && markov_walk_kv_diag_layer(layer) {
        if let Some((w_k, w_v)) = attn_kv_projection_weights(weights, layer) {
            let dense_k = dot_proj_gpu(&h_norm, w_k, Some(backend));
            let dense_v = dot_proj_gpu(&h_norm, w_v, Some(backend));
            let walk_k = walk_project_topk(&h_norm, w_k, kv_dim)?;
            let walk_v = walk_project_topk(&h_norm, w_v, kv_dim)?;
            let path = if used_q4k_projection { "q4k" } else { "f32" };
            print_walk_kv_diag(layer, path, "K", "actual_vs_f32", &k, &dense_k);
            print_walk_kv_diag(layer, path, "V", "actual_vs_f32", &v, &dense_v);
            print_walk_kv_diag(layer, path, "K", "f32_vs_walk_full", &dense_k, &walk_k);
            print_walk_kv_diag(layer, path, "V", "f32_vs_walk_full", &dense_v, &walk_v);
            print_walk_kv_diag(layer, path, "K", "actual_vs_walk_full", &k, &walk_k);
            print_walk_kv_diag(layer, path, "V", "actual_vs_walk_full", &v, &walk_v);
        }
    }

    if let Some(bias) = arch
        .attn_k_bias_key(layer)
        .and_then(|k| weights.vectors.get(&k))
    {
        add_bias(&mut k, bias);
    }
    if let Some(bias) = arch
        .attn_v_bias_key(layer)
        .and_then(|k| weights.vectors.get(&k))
    {
        add_bias(&mut v, bias);
    }
    if arch.has_v_norm() {
        v = rms_norm_heads_no_weight(&v, num_kv, head_dim);
    }
    let k_normed = match arch
        .attn_k_norm_key(layer)
        .and_then(|k| weights.vectors.get(&k))
    {
        Some(norm_w) => rms_norm_qk_for_arch(&k, norm_w, num_kv, head_dim, qk_norm_off, arch),
        None => k,
    };
    // The attention step rotates the query with this same plan; a K rotated
    // from the bare base and fraction misses the frequency scaling and the
    // position divisor.
    let rope = layer_rope_plan(arch, layer, head_dim).ok()?;
    let k_rope = apply_rope_plan(&k_normed, num_kv, head_dim, abs_start, &rope);
    Some((k_rope, v))
}

/// Type alias for an attention K/V projection weight pair as stored in
/// `weights.tensors` (Arc-shared, `Ix2`). Used by `attn_kv_projection_weights`
/// to keep its signature readable; the clippy `type_complexity` lint
/// triggers on the inline tuple form.
type AttnKvWeightPair<'a> = (
    &'a ArrayBase<ndarray::OwnedArcRepr<f32>, Ix2>,
    &'a ArrayBase<ndarray::OwnedArcRepr<f32>, Ix2>,
);

fn attn_kv_projection_weights<'a>(
    weights: larql_inference::WeightsView<'a>,
    layer: usize,
) -> Option<AttnKvWeightPair<'a>> {
    let arch = &*weights.arch;
    let w_k = weights.tensor(&arch.attn_k_key(layer))?;
    let v_from_k = !weights.has_tensor(&arch.attn_v_key(layer));
    let w_v = if v_from_k {
        w_k
    } else {
        weights.tensor(&arch.attn_v_key(layer))?
    };
    Some((w_k, w_v))
}

/// Experimental Markov-KV walk gate.
///
/// Set `LARQL_MARKOV_WALK_KV_TOPK=N` to replace the K/V projection
/// matmul with row-wise top-K projection. By default it applies to all
/// layers; restrict it with `LARQL_MARKOV_WALK_KV_LAYERS=5-20,26`.
fn markov_walk_kv_top_k(layer: usize, kv_dim: usize) -> Option<usize> {
    let top_k = markov_walk_kv_requested_top_k(kv_dim)?;
    if let Some(select_layer) = markov_walk_kv_select_at() {
        if layer == select_layer {
            return None;
        }
    }
    if let Some(spec) = read_markov_env("LARQL_MARKOV_WALK_KV_LAYERS") {
        if !layer_in_spec(&spec, layer) {
            return None;
        }
    }
    Some(top_k)
}

fn markov_walk_kv_requested_top_k(kv_dim: usize) -> Option<usize> {
    let raw = read_markov_env("LARQL_MARKOV_WALK_KV_TOPK")?;
    let top_k = raw.trim().parse::<usize>().ok()?;
    if top_k == 0 {
        return None;
    }
    Some(top_k.min(kv_dim))
}

fn markov_walk_kv_select_at() -> Option<usize> {
    read_markov_env("LARQL_MARKOV_WALK_KV_SELECT_AT")?
        .trim()
        .parse()
        .ok()
}

fn markov_walk_kv_diag_enabled() -> bool {
    read_markov_env("LARQL_MARKOV_WALK_KV_DIAG")
        .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "on"))
}

fn markov_kv_force_f32_projection() -> bool {
    read_markov_env("LARQL_MARKOV_KV_FORCE_F32")
        .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "on"))
}

/// In-place hot-K/V append on the resident walk's steady state (default ON).
/// When enabled, step 2+ appends the new K/V row into the doubling-capacity
/// `hot_kv` buffer and attends over views — O(L) total cache copy vs the
/// owned-concat path's O(L²). Set `LARQL_MARKOV_INPLACE_KV=0` to fall back to
/// the owned concat: the reference the parity test A/Bs against, and a
/// production escape hatch. Both paths are bit-identical (proven by
/// `run_..._inplace ≡ run_..._q4k_direct` at the compute level and the
/// engine-level A/B test). Shared with the codec twin (same mechanism, one
/// toggle for both residual engines).
pub(crate) fn markov_inplace_kv_enabled() -> bool {
    !matches!(
        read_markov_env("LARQL_MARKOV_INPLACE_KV").as_deref(),
        Some("0") | Some("false") | Some("off") | Some("no")
    )
}

fn markov_walk_kv_diag_layer(layer: usize) -> bool {
    // Env-var absent → true (diag applies to all layers); present → check
    // the comma-list. This was a `map_or(true, ..)` while the workspace
    // pinned MSRV 1.80, since `is_none_or` stabilised in 1.82; the MSRV is
    // 1.88 now, so it says what it means.
    read_markov_env("LARQL_MARKOV_WALK_KV_LAYERS").is_none_or(|spec| layer_in_spec(&spec, layer))
}

fn layer_in_spec(spec: &str, layer: usize) -> bool {
    spec.split(',').any(|part| {
        let part = part.trim();
        if part.is_empty() {
            return false;
        }
        if let Some((start, end)) = part.split_once('-') {
            let Some(start) = start.trim().parse::<usize>().ok() else {
                return false;
            };
            let Some(end) = end.trim().parse::<usize>().ok() else {
                return false;
            };
            return start <= layer && layer <= end;
        }
        part.parse::<usize>() == Ok(layer)
    })
}

fn cache_walk_kv_selection<SK, SV>(
    select_layer: usize,
    top_k: usize,
    x: &Array2<f32>,
    w_k: &ArrayBase<SK, Ix2>,
    w_v: &ArrayBase<SV, Ix2>,
) where
    SK: Data<Elem = f32>,
    SV: Data<Elem = f32>,
{
    let k_indices = walk_select_topk_indices(x, w_k, top_k);
    let v_indices = walk_select_topk_indices(x, w_v, top_k);
    let selection = WalkKvSelection {
        select_layer,
        top_k,
        seq_len: x.shape()[0],
        k_indices,
        v_indices,
    };
    WALK_KV_SELECTION.with(|slot| {
        *slot.borrow_mut() = Some(selection);
    });
}

fn walk_select_topk_indices<S>(
    x: &Array2<f32>,
    weights: &ArrayBase<S, Ix2>,
    top_k: usize,
) -> Vec<Vec<usize>>
where
    S: Data<Elem = f32>,
{
    (0..x.shape()[0])
        .map(|row_idx| {
            let pairs = walk_select_topk_scores(x.row(row_idx), weights, top_k);
            pairs.into_iter().map(|(idx, _)| idx).collect()
        })
        .collect()
}

fn walk_project_topk<S>(
    x: &Array2<f32>,
    weights: &ArrayBase<S, Ix2>,
    top_k: usize,
) -> Option<Array2<f32>>
where
    S: Data<Elem = f32>,
{
    let seq_len = x.shape()[0];
    let hidden = x.shape()[1];
    let rows = weights.shape()[0];
    if weights.shape()[1] != hidden || top_k == 0 {
        return None;
    }

    let mut out = Array2::<f32>::zeros((seq_len, rows));
    for row_idx in 0..seq_len {
        for (out_idx, score) in walk_select_topk_scores(x.row(row_idx), weights, top_k) {
            out[[row_idx, out_idx]] = score;
        }
    }
    Some(out)
}

fn walk_select_topk_scores<S>(
    x_row: ArrayView1<'_, f32>,
    weights: &ArrayBase<S, Ix2>,
    top_k: usize,
) -> Vec<(usize, f32)>
where
    S: Data<Elem = f32>,
{
    let rows = weights.shape()[0];
    let k = top_k.min(rows);
    let mut scores: Vec<(usize, f32)> = (0..rows)
        .map(|out_idx| (out_idx, dot_rows(x_row, weights.row(out_idx))))
        .collect();
    if k < scores.len() {
        scores.select_nth_unstable_by(k, compare_abs_desc);
        scores.truncate(k);
    }
    scores
}

fn walk_project_cached_topk<S>(
    x: &Array2<f32>,
    weights: &ArrayBase<S, Ix2>,
    top_k: usize,
    select_layer: usize,
    projection: KvProjection,
) -> Option<Array2<f32>>
where
    S: Data<Elem = f32>,
{
    let seq_len = x.shape()[0];
    let hidden = x.shape()[1];
    let rows = weights.shape()[0];
    if weights.shape()[1] != hidden || top_k == 0 {
        return None;
    }

    let indices = WALK_KV_SELECTION.with(|slot| {
        let borrowed = slot.borrow();
        let selection = borrowed.as_ref()?;
        if selection.select_layer != select_layer
            || selection.top_k != top_k.min(rows)
            || selection.seq_len != seq_len
        {
            return None;
        }
        Some(match projection {
            KvProjection::K => selection.k_indices.clone(),
            KvProjection::V => selection.v_indices.clone(),
        })
    })?;

    let mut out = Array2::<f32>::zeros((seq_len, rows));
    for row_idx in 0..seq_len {
        let x_row = x.row(row_idx);
        for &out_idx in indices.get(row_idx)? {
            if out_idx >= rows {
                return None;
            }
            out[[row_idx, out_idx]] = dot_rows(x_row, weights.row(out_idx));
        }
    }
    Some(out)
}

fn compare_abs_desc(a: &(usize, f32), b: &(usize, f32)) -> Ordering {
    b.1.abs().partial_cmp(&a.1.abs()).unwrap_or(Ordering::Equal)
}

fn dot_rows(a: ArrayView1<'_, f32>, b: ArrayView1<'_, f32>) -> f32 {
    a.iter().zip(b.iter()).map(|(x, w)| x * w).sum()
}

fn print_walk_kv_diag(
    layer: usize,
    path: &str,
    projection: &str,
    label: &str,
    a: &Array2<f32>,
    b: &Array2<f32>,
) {
    let (max_abs, rms, cos) = array_diff_stats(a, b);
    eprintln!(
        "[walk-kv-diag] layer={layer:02} path={path} proj={projection} cmp={label} max_abs={max_abs:.6e} rms={rms:.6e} cos={cos:.9}"
    );
}

fn array_diff_stats(a: &Array2<f32>, b: &Array2<f32>) -> (f64, f64, f64) {
    if a.shape() != b.shape() {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    let mut max_abs = 0.0f64;
    let mut sum_sq_diff = 0.0f64;
    let mut dot = 0.0f64;
    let mut norm_a = 0.0f64;
    let mut norm_b = 0.0f64;
    let mut n = 0usize;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let x = x as f64;
        let y = y as f64;
        let diff = x - y;
        max_abs = max_abs.max(diff.abs());
        sum_sq_diff += diff * diff;
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
        n += 1;
    }
    let rms = if n == 0 {
        0.0
    } else {
        (sum_sq_diff / n as f64).sqrt()
    };
    let denom = norm_a.sqrt() * norm_b.sqrt();
    let cos = if denom == 0.0 { 1.0 } else { dot / denom };
    (max_abs, rms, cos)
}

fn parse_quant_format(fmt: &str) -> Option<QuantFormat> {
    match fmt {
        "Q4_K" => Some(QuantFormat::Q4_K),
        "Q4_KF" => Some(QuantFormat::Q4_KF),
        "Q6_K" => Some(QuantFormat::Q6_K),
        _ => None,
    }
}

/// Equivalent Standard KV memory in bytes for `seq_len` tokens (FP16).
pub fn kv_memory_bytes_for_seq(weights: larql_inference::WeightsView, seq_len: usize) -> usize {
    let arch = &*weights.arch;
    (0..weights.num_layers)
        .map(|l| {
            let kv_dim = arch.num_kv_heads_for_layer(l) * arch.head_dim_for_layer(l);
            seq_len * kv_dim * 2 * 2
        })
        .sum()
}

pub(super) fn last_row(h: &Array2<f32>) -> Array2<f32> {
    let last = h.shape()[0] - 1;
    h.slice(s![last..=last, ..]).to_owned()
}

#[cfg(test)]
mod tests;
