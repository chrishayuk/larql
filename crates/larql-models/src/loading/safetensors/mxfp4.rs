//! MXFP4 packed-expert detection and per-expert dequantisation.
//!
//! Split out of `safetensors.rs` (ROADMAP H5b). GPT-OSS ships its MoE
//! experts as packed `*_blocks` / `*_scales` pairs rather than one tensor
//! per expert; this module recognises that layout and expands it into the
//! per-expert Mixtral-style keys the rest of the loader expects.

use std::collections::HashMap;

use ndarray::Array2;
use safetensors::tensor::TensorView;

use crate::detect::ModelError;

use super::shards::ShardViews;
use super::{
    normalize_key, tensor_to_f32, BLOCK_SPARSE_ROUTER_WEIGHT, MIXTRAL_DOWN_PROJ, MIXTRAL_GATE_PROJ,
    MIXTRAL_UP_PROJ, MXFP4_ROUTER_WEIGHT,
};

// Packed-expert tensor-name suffixes. These name the MXFP4 layout, so
// they live with the code that understands it rather than in the shard
// walker that merely passes names through.
pub(super) const MXFP4_GATE_UP_BLOCKS_SUFFIX: &str = ".gate_up_proj_blocks";
pub(super) const MXFP4_BLOCKS_SUFFIX: &str = "_blocks";
pub(super) const MXFP4_SCALES_SUFFIX: &str = "_scales";
pub(super) const MXFP4_GATE_UP_BLOCKS: &str = "gate_up_proj_blocks";
pub(super) const MXFP4_EXPERTS_GATE_UP_BLOCKS: &str = "experts.gate_up_proj_blocks";
pub(super) const MXFP4_DOWN_BLOCKS: &str = "down_proj_blocks";

/// Values one MXFP4 scale covers, and how many share a byte.
const ELEMENTS_PER_GROUP: usize = 32;
const NIBBLES_PER_BYTE: usize = 2;

/// Load GPT-OSS MXFP4 packed expert tensors from a safetensors file into the
/// weights map, using per-expert Mixtral-style key names.
///
/// GPT-OSS stores experts as:
///   layers.{L}.mlp.experts.gate_up_proj_blocks: [experts, 2*hidden, groups, 16] U8
///   layers.{L}.mlp.experts.gate_up_proj_scales: [experts, 2*hidden, groups] U8
///   layers.{L}.mlp.experts.down_proj_blocks: [experts, hidden, groups, 16] U8
///   layers.{L}.mlp.experts.down_proj_scales: [experts, hidden, groups] U8
///
/// Dequantization and gate/up splitting are handled by `quant::mxfp4`.
/// Output keys follow Mixtral conventions:
///   layers.{L}.block_sparse_moe.experts.{E}.w1.weight (gate)
///   layers.{L}.block_sparse_moe.experts.{E}.w3.weight (up)
///   layers.{L}.block_sparse_moe.experts.{E}.w2.weight (down)
///
/// The four tensors of a layer may sit in different shards. One that is absent
/// from all of them is an error: the layer would load without that projection.
pub(super) fn load_mxfp4_expert_tensors(
    views: &ShardViews,
    prefixes: &[&str],
    skip_key: &impl Fn(&str) -> bool,
    tensors: &mut HashMap<String, crate::WeightArray>,
) -> Result<(), ModelError> {
    for name in views.names() {
        if name.ends_with(MXFP4_DOWN_BLOCKS) {
            // Loaded below with its layer's gate/up tensor, so that must exist.
            let gate_up = name.replace(MXFP4_DOWN_BLOCKS, MXFP4_GATE_UP_BLOCKS);
            if !skip_key(&normalize_key(name, prefixes)) {
                companion(views, &gate_up, name)?;
            }
        }
        if !name.ends_with(MXFP4_GATE_UP_BLOCKS_SUFFIX) {
            continue;
        }
        let base_key = normalize_key(name, prefixes);
        let layer_prefix = base_key.split(".mlp.").next().unwrap_or("");
        let gate_up = PackedExperts::find(views, name)?;
        let wanted = |projection: &str| {
            (0..gate_up.experts).any(|e| !skip_key(&mxfp4_expert_key(layer_prefix, e, projection)))
        };
        let mut insert = |expert: usize, projection: &str, rows: usize, data: Vec<f32>| {
            let key = mxfp4_expert_key(layer_prefix, expert, projection);
            if !skip_key(&key) {
                let columns = data.len().checked_div(rows).unwrap_or(0);
                let array = Array2::from_shape_vec((rows, columns), data)
                    .map_err(|e| ModelError::Parse(format!("{key}: {e}")))?;
                tensors.insert(key, array.into_shared());
            }
            Ok::<_, ModelError>(())
        };

        // Dequantize and split fused gate_up → separate gate (w1) and up (w3).
        if wanted(MIXTRAL_GATE_PROJ) || wanted(MIXTRAL_UP_PROJ) {
            let half = gate_up.out_features / 2;
            let (gate_experts, up_experts) = crate::quant::mxfp4::split_gate_up_experts(
                gate_up.blocks.data(),
                gate_up.scales.data(),
                gate_up.experts,
                gate_up.out_features,
                gate_up.groups,
            )?;
            for (e, (gate, up)) in gate_experts.into_iter().zip(up_experts).enumerate() {
                insert(e, MIXTRAL_GATE_PROJ, half, gate)?;
                insert(e, MIXTRAL_UP_PROJ, half, up)?;
            }
        }

        if wanted(MIXTRAL_DOWN_PROJ) {
            let down_name = name.replace(MXFP4_GATE_UP_BLOCKS, MXFP4_DOWN_BLOCKS);
            companion(views, &down_name, name)?;
            let down = PackedExperts::find(views, &down_name)?;
            if down.experts != gate_up.experts {
                return Err(ModelError::Parse(format!(
                    "{down_name} holds {} experts but {name} holds {}",
                    down.experts, gate_up.experts
                )));
            }
            let down_experts = crate::quant::mxfp4::dequantize_all_experts(
                down.blocks.data(),
                down.scales.data(),
                down.experts,
                down.out_features,
                down.groups,
            )?;
            for (e, data) in down_experts.into_iter().enumerate() {
                insert(e, MIXTRAL_DOWN_PROJ, down.out_features, data)?;
            }
        }

        // Remap router: mlp.router.weight → block_sparse_moe.gate.weight
        let router_name = name.replace(MXFP4_EXPERTS_GATE_UP_BLOCKS, MXFP4_ROUTER_WEIGHT);
        let router_key = format!("{layer_prefix}.{BLOCK_SPARSE_ROUTER_WEIGHT}");
        if let Some(router) = views.get(&router_name).filter(|_| !skip_key(&router_key)) {
            if let ([rows, columns], Ok(data)) = (router.shape(), tensor_to_f32(&router)) {
                tensors.insert(
                    router_key,
                    Array2::from_shape_vec((*rows, *columns), data)
                        .map_err(|e| ModelError::Parse(e.to_string()))?
                        .into_shared(),
                );
            }
        }
    }

    Ok(())
}

/// A packed `*_blocks` tensor with its `*_scales`.
struct PackedExperts<'a> {
    blocks: TensorView<'a>,
    scales: TensorView<'a>,
    experts: usize,
    out_features: usize,
    groups: usize,
}

impl<'a> PackedExperts<'a> {
    fn find(views: &ShardViews<'a>, blocks_name: &str) -> Result<Self, ModelError> {
        let scales_name = blocks_name.replace(MXFP4_BLOCKS_SUFFIX, MXFP4_SCALES_SUFFIX);
        let blocks = companion(views, blocks_name, blocks_name)?;
        let scales = companion(views, &scales_name, blocks_name)?;
        let &[experts, out_features, groups, _] = blocks.shape() else {
            return Err(ModelError::Parse(format!(
                "{blocks_name} has shape {:?}; packed MXFP4 experts are \
                 [experts, features, groups, bytes]",
                blocks.shape()
            )));
        };
        Ok(Self {
            blocks,
            scales,
            experts,
            out_features,
            groups,
        })
    }
}

/// `name`, which `wanted_by` cannot be decoded without, from any shard.
fn companion<'a>(
    views: &ShardViews<'a>,
    name: &str,
    wanted_by: &str,
) -> Result<TensorView<'a>, ModelError> {
    views.get(name).ok_or_else(|| {
        ModelError::Parse(format!(
            "{wanted_by} needs {name}, which no shard of this checkpoint contains"
        ))
    })
}

/// Key for one dequantised MXFP4 expert projection.
///
/// `layer_prefix` here comes from splitting a packed tensor name at `.mlp.`,
/// so it has no trailing separator; the shared builder expects one, the way
/// [`ModelArchitecture::layer_prefix`](crate::ModelArchitecture::layer_prefix)
/// supplies it. The convention itself lives in
/// [`crate::tensor_keys::mxfp4_dequantised`] so the architecture that
/// advertises these keys and the loader that writes them cannot drift.
fn mxfp4_expert_key(layer_prefix: &str, expert_id: usize, projection: &str) -> String {
    crate::tensor_keys::mxfp4_dequantised::projection(
        &format!("{layer_prefix}."),
        expert_id,
        projection,
    )
}

/// Per-expert MXFP4 dequantization (DeepSeek-V4 family).
///
/// DeepSeek-V4 stores expert weights one (.weight, .scale) pair per
/// (expert, projection) — `layers.X.ffn.experts.E.w1.weight` (I8 packed FP4) +
/// `layers.X.ffn.experts.E.w1.scale` (F8_E8M0 scales), ditto w2/w3. This is
/// distinct from GPT-OSS's fused `experts.gate_up_proj_blocks` layout that
/// `load_mxfp4_expert_tensors` handles.
///
/// Detects the format by scanning for `*.experts.<digit>.w[123].weight` tensors
/// with `I8` dtype. For each match, looks up the companion `.scale` (`F8_E8M0`)
/// in any shard and dequantizes via `quant::mxfp4::dequantize_expert`. A match
/// whose companion is absent or does not fit is an error: the packed nibbles
/// mean nothing on their own.
///
/// Returns the set of tensor names that were consumed (both `.weight` and
/// `.scale`) so the main loading loop can skip them.
pub(super) fn dequantize_per_expert_mxfp4(
    views: &ShardViews,
    prefixes: &[&str],
    skip_key: &impl Fn(&str) -> bool,
    tensors: &mut HashMap<String, crate::WeightArray>,
) -> Result<std::collections::HashSet<String>, ModelError> {
    use std::collections::HashSet;
    let mut consumed: HashSet<String> = HashSet::new();

    // Match V4-style per-expert weights: any tensor name containing
    // ".experts.<int>.w<1|2|3>.weight" — broad enough to catch both the
    // full `model.layers.X.ffn.experts.E.wY.weight` (HF default) and any
    // shortened variant (`layers.X.ffn.experts.E.wY.weight`).
    let is_v4_expert_weight = |name: &str| -> bool {
        if !name.ends_with(".w1.weight")
            && !name.ends_with(".w2.weight")
            && !name.ends_with(".w3.weight")
        {
            return false;
        }
        // Must have ".experts.<digit>" before the .wN.weight suffix
        if let Some(idx) = name.rfind(".experts.") {
            let after = &name[idx + ".experts.".len()..];
            if let Some(dot) = after.find('.') {
                return after[..dot].chars().all(|c| c.is_ascii_digit());
            }
        }
        false
    };

    for name in views.names() {
        if !is_v4_expert_weight(name) {
            continue;
        }
        // V4 packed FP4 weights are stored as I8 (signed) per the safetensors
        // header; any other dtype is an ordinary weight for the main loop.
        let Some(weight) = views
            .get(name)
            .filter(|view| view.dtype() == safetensors::Dtype::I8)
        else {
            continue;
        };
        let scale_name = name.replacen(".weight", ".scale", 1);
        let key = normalize_key(name, prefixes);
        if !skip_key(&key) {
            let scale = companion(views, &scale_name, name)?;
            // weight: (out_features, packed_in/2). scale: (out_features, groups).
            let (&[out_features, packed], &[scale_rows, groups]) = (weight.shape(), scale.shape())
            else {
                return Err(mismatched_scale(name, &weight, &scale));
            };
            let in_features = groups.checked_mul(ELEMENTS_PER_GROUP);
            if scale.dtype() != safetensors::Dtype::F8_E8M0
                || scale_rows != out_features
                || packed.checked_mul(NIBBLES_PER_BYTE) != in_features
            {
                return Err(mismatched_scale(name, &weight, &scale));
            }
            let unpacked = crate::quant::mxfp4::dequantize_expert(
                weight.data(),
                scale.data(),
                out_features,
                groups,
            )?;
            let array = Array2::from_shape_vec((out_features, packed * NIBBLES_PER_BYTE), unpacked)
                .map_err(|e| ModelError::Parse(e.to_string()))?;
            tensors.insert(key, array.into_shared());
        }
        consumed.insert(name.to_string());
        consumed.insert(scale_name);
    }

    Ok(consumed)
}

fn mismatched_scale(name: &str, weight: &TensorView, scale: &TensorView) -> ModelError {
    ModelError::Parse(format!(
        "{name} ({:?} {:?}) is not described by its scale ({:?} {:?}); expected one F8_E8M0 \
         scale per row and group of {ELEMENTS_PER_GROUP} packed FP4 values",
        weight.dtype(),
        weight.shape(),
        scale.dtype(),
        scale.shape(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::{tensor::TensorView, Dtype};

    /// Build an in-memory safetensors buffer. Returned as bytes because
    /// `SafeTensors::deserialize` borrows them, so the caller must own the
    /// buffer for as long as the parsed view lives.
    fn st_bytes(tensors: Vec<(&str, Dtype, Vec<usize>, Vec<u8>)>) -> Vec<u8> {
        let owned: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = tensors
            .into_iter()
            .map(|(n, d, s, b)| (n.to_string(), d, s, b))
            .collect();
        let views: Vec<(String, TensorView)> = owned
            .iter()
            .map(|(n, d, s, b)| (n.clone(), TensorView::new(*d, s.clone(), b).unwrap()))
            .collect();
        safetensors::serialize(views, None).unwrap()
    }

    fn never_skip() -> impl Fn(&str) -> bool {
        |_: &str| false
    }

    #[test]
    fn expert_key_follows_the_shared_mixtral_convention() {
        // The doc contract: `layer_prefix` arrives with no trailing dot and
        // the helper supplies it. A drift here silently produces keys the
        // architecture never advertises.
        let k = mxfp4_expert_key("layers.3", 7, MIXTRAL_GATE_PROJ);
        assert_eq!(
            k,
            crate::tensor_keys::mxfp4_dequantised::projection("layers.3.", 7, MIXTRAL_GATE_PROJ)
        );
        assert!(
            k.contains("layers.3."),
            "prefix must gain its separator: {k}"
        );
        assert!(!k.contains("layers.3.."), "and must not double it: {k}");
    }

    // ── dequantize_per_expert_mxfp4 ──────────────────────────────────────
    //
    // A tensor that is not a V4 expert is left to the main loop. One that is,
    // but cannot be decoded, is an error.

    #[test]
    fn v4_ignores_names_without_an_experts_index() {
        // `.w1.weight` alone is not enough — the `.experts.<digit>.` segment
        // is what distinguishes a V4 expert from an ordinary projection.
        let buf = st_bytes(vec![(
            "layers.0.ffn.w1.weight",
            Dtype::I8,
            vec![2, 16],
            vec![0u8; 32],
        )]);
        let views = ShardViews::new([&buf[..]]).unwrap();
        let mut tensors = HashMap::new();
        let consumed =
            dequantize_per_expert_mxfp4(&views, &[], &never_skip(), &mut tensors).unwrap();
        assert!(consumed.is_empty());
        assert!(tensors.is_empty());
    }

    #[test]
    fn v4_ignores_a_non_numeric_expert_segment() {
        let name = "layers.0.ffn.experts.shared.w1.weight";
        let buf = st_bytes(vec![(name, Dtype::I8, vec![2, 16], vec![0u8; 32])]);
        let views = ShardViews::new([&buf[..]]).unwrap();
        let mut tensors = HashMap::new();
        let consumed =
            dequantize_per_expert_mxfp4(&views, &[], &never_skip(), &mut tensors).unwrap();
        assert!(consumed.is_empty(), "`experts.shared` is not an index");
    }

    #[test]
    fn v4_ignores_a_correctly_named_tensor_of_the_wrong_dtype() {
        // Right name, wrong dtype: an F32 expert is a dense weight the main
        // loop must still see, not an MXFP4 one to unpack here.
        let name = "layers.0.ffn.experts.0.w1.weight";
        let buf = st_bytes(vec![(name, Dtype::F32, vec![2, 4], vec![0u8; 32])]);
        let views = ShardViews::new([&buf[..]]).unwrap();
        let mut tensors = HashMap::new();
        let consumed =
            dequantize_per_expert_mxfp4(&views, &[], &never_skip(), &mut tensors).unwrap();
        assert!(consumed.is_empty());
        assert!(tensors.is_empty(), "must be left for the main loop");
    }

    #[test]
    fn v4_refuses_an_i8_expert_with_no_scale_companion() {
        let name = "layers.0.ffn.experts.0.w1.weight";
        let buf = st_bytes(vec![(name, Dtype::I8, vec![2, 16], vec![0u8; 32])]);
        let views = ShardViews::new([&buf[..]]).unwrap();
        let mut tensors = HashMap::new();
        let err =
            dequantize_per_expert_mxfp4(&views, &[], &never_skip(), &mut tensors).unwrap_err();
        assert!(err.to_string().contains("w1.scale"), "{err}");
        assert!(tensors.is_empty());
    }

    #[test]
    fn v4_refuses_a_scale_of_the_wrong_dtype() {
        let w = "layers.0.ffn.experts.0.w1.weight";
        let s = "layers.0.ffn.experts.0.w1.scale";
        let buf = st_bytes(vec![
            (w, Dtype::I8, vec![2, 16], vec![0u8; 32]),
            (s, Dtype::U8, vec![2, 1], vec![127u8; 2]),
        ]);
        let views = ShardViews::new([&buf[..]]).unwrap();
        let mut tensors = HashMap::new();
        let err =
            dequantize_per_expert_mxfp4(&views, &[], &never_skip(), &mut tensors).unwrap_err();
        assert!(err.to_string().contains("F8_E8M0"), "{err}");
        assert!(tensors.is_empty());
    }

    #[test]
    fn v4_refuses_a_row_count_mismatch_between_weight_and_scale() {
        let w = "layers.0.ffn.experts.0.w1.weight";
        let s = "layers.0.ffn.experts.0.w1.scale";
        let buf = st_bytes(vec![
            (w, Dtype::I8, vec![2, 16], vec![0u8; 32]),
            // 3 rows of scale against 2 rows of weight.
            (s, Dtype::F8_E8M0, vec![3, 1], vec![127u8; 3]),
        ]);
        let views = ShardViews::new([&buf[..]]).unwrap();
        let mut tensors = HashMap::new();
        let err =
            dequantize_per_expert_mxfp4(&views, &[], &never_skip(), &mut tensors).unwrap_err();
        assert!(err.to_string().contains("[3, 1]"), "{err}");
        assert!(tensors.is_empty());
    }

    #[test]
    fn v4_refuses_a_packed_width_that_contradicts_the_group_count() {
        // The layout assertion: weight cols × 2 nibbles must equal
        // groups × 32. Here 16 cols → 32 values, but 2 groups claim 64.
        let w = "layers.0.ffn.experts.0.w1.weight";
        let s = "layers.0.ffn.experts.0.w1.scale";
        let buf = st_bytes(vec![
            (w, Dtype::I8, vec![2, 16], vec![0u8; 32]),
            (s, Dtype::F8_E8M0, vec![2, 2], vec![127u8; 4]),
        ]);
        let views = ShardViews::new([&buf[..]]).unwrap();
        let mut tensors = HashMap::new();
        let err =
            dequantize_per_expert_mxfp4(&views, &[], &never_skip(), &mut tensors).unwrap_err();
        assert!(err.to_string().contains("[2, 2]"), "{err}");
        assert!(tensors.is_empty());
    }

    #[test]
    fn v4_dequantises_a_well_formed_expert_and_reports_both_names_consumed() {
        // out_features = 2, one group of 32 → 16 packed bytes per row.
        let w = "layers.0.ffn.experts.0.w1.weight";
        let s = "layers.0.ffn.experts.0.w1.scale";
        let buf = st_bytes(vec![
            (w, Dtype::I8, vec![2, 16], vec![0x21u8; 32]),
            // 127 → 2^0 = 1.0, so the dequantised values are the raw table.
            (s, Dtype::F8_E8M0, vec![2, 1], vec![127u8; 2]),
        ]);
        let views = ShardViews::new([&buf[..]]).unwrap();
        let mut tensors = HashMap::new();
        let consumed =
            dequantize_per_expert_mxfp4(&views, &[], &never_skip(), &mut tensors).unwrap();

        assert_eq!(consumed.len(), 2, "both weight and scale are consumed");
        assert!(consumed.contains(w) && consumed.contains(s));
        let arr = tensors.get(w).expect("dequantised expert must be inserted");
        assert_eq!(arr.shape(), &[2, 32], "groups*32 columns");
    }

    // ── load_mxfp4_expert_tensors (GPT-OSS fused layout) ─────────────────

    /// The main loop skips every `*_blocks` tensor, so a down projection with
    /// no gate/up partner would otherwise vanish.
    #[test]
    fn fused_loader_refuses_down_blocks_without_their_gate_up() {
        let name = "layers.0.mlp.experts.down_proj_blocks";
        let buf = st_bytes(vec![(name, Dtype::U8, vec![1, 2, 1, 16], vec![0u8; 32])]);
        let views = ShardViews::new([&buf[..]]).unwrap();
        let mut tensors = HashMap::new();
        let err = load_mxfp4_expert_tensors(&views, &[], &never_skip(), &mut tensors).unwrap_err();
        assert!(err.to_string().contains("gate_up_proj_blocks"), "{err}");
    }

    #[test]
    fn v4_refuses_a_scale_that_is_not_a_matrix() {
        let w = "layers.0.ffn.experts.0.w1.weight";
        let s = "layers.0.ffn.experts.0.w1.scale";
        let buf = st_bytes(vec![
            (w, Dtype::I8, vec![2, 16], vec![0u8; 32]),
            (s, Dtype::F8_E8M0, vec![2], vec![127u8; 2]),
        ]);
        let views = ShardViews::new([&buf[..]]).unwrap();
        let err = dequantize_per_expert_mxfp4(&views, &[], &never_skip(), &mut HashMap::new())
            .unwrap_err();
        assert!(err.to_string().contains(w), "{err}");
    }

    /// Loading the smaller count would leave some experts without a down
    /// projection.
    #[test]
    fn fused_loader_refuses_mismatched_expert_counts() {
        let buf = st_bytes(vec![
            (
                "layers.0.mlp.experts.gate_up_proj_blocks",
                Dtype::U8,
                vec![2, 2, 1, 16],
                vec![0x21u8; 64],
            ),
            (
                "layers.0.mlp.experts.gate_up_proj_scales",
                Dtype::U8,
                vec![2, 2, 1],
                vec![127u8; 4],
            ),
            (
                "layers.0.mlp.experts.down_proj_blocks",
                Dtype::U8,
                vec![1, 2, 1, 16],
                vec![0x21u8; 32],
            ),
            (
                "layers.0.mlp.experts.down_proj_scales",
                Dtype::U8,
                vec![1, 2, 1],
                vec![127u8; 2],
            ),
        ]);
        let views = ShardViews::new([&buf[..]]).unwrap();
        let err =
            load_mxfp4_expert_tensors(&views, &[], &never_skip(), &mut HashMap::new()).unwrap_err();
        assert!(err.to_string().contains("holds 1 experts"), "{err}");
    }

    #[test]
    fn fused_loader_errors_when_the_scales_companion_is_absent() {
        let name = "layers.0.mlp.experts.gate_up_proj_blocks";
        let buf = st_bytes(vec![(name, Dtype::U8, vec![1, 2, 1, 16], vec![0u8; 32])]);
        let views = ShardViews::new([&buf[..]]).unwrap();
        let mut tensors = HashMap::new();
        let err = load_mxfp4_expert_tensors(&views, &[], &never_skip(), &mut tensors).unwrap_err();
        assert!(
            format!("{err}").contains("gate_up_proj_scales"),
            "error should name the missing side: {err}"
        );
    }

    #[test]
    fn fused_loader_refuses_a_blocks_tensor_that_is_not_four_dimensional() {
        // A 3-D blocks tensor cannot carry [experts, out, groups, 16].
        let b = "layers.0.mlp.experts.gate_up_proj_blocks";
        let s = "layers.0.mlp.experts.gate_up_proj_scales";
        let buf = st_bytes(vec![
            (b, Dtype::U8, vec![2, 1, 16], vec![0u8; 32]),
            (s, Dtype::U8, vec![2, 1], vec![127u8; 2]),
        ]);
        let views = ShardViews::new([&buf[..]]).unwrap();
        let mut tensors = HashMap::new();
        let err = load_mxfp4_expert_tensors(&views, &[], &never_skip(), &mut tensors).unwrap_err();
        assert!(err.to_string().contains("[2, 1, 16]"), "{err}");
    }

    #[test]
    fn fused_loader_honours_skip_key_and_does_no_work_when_everything_is_filtered() {
        // `should_load_gate_up` is the guard that makes a fully-skipped
        // layer cheap: with every key filtered, nothing is dequantised.
        let b = "layers.0.mlp.experts.gate_up_proj_blocks";
        let s = "layers.0.mlp.experts.gate_up_proj_scales";
        let buf = st_bytes(vec![
            (b, Dtype::U8, vec![1, 2, 1, 16], vec![0x21u8; 32]),
            (s, Dtype::U8, vec![1, 2, 1], vec![127u8; 2]),
        ]);
        let views = ShardViews::new([&buf[..]]).unwrap();
        let mut tensors = HashMap::new();
        let skip_all = |_: &str| true;
        load_mxfp4_expert_tensors(&views, &[], &skip_all, &mut tensors).unwrap();
        assert!(tensors.is_empty(), "skip_key must suppress every insert");
    }

    #[test]
    fn fused_loader_splits_gate_and_up_into_separate_mixtral_keys() {
        // out_features = 2 → half = 1: one gate row (w1) and one up row (w3).
        let b = "layers.0.mlp.experts.gate_up_proj_blocks";
        let s = "layers.0.mlp.experts.gate_up_proj_scales";
        let buf = st_bytes(vec![
            (b, Dtype::U8, vec![1, 2, 1, 16], vec![0x21u8; 32]),
            (s, Dtype::U8, vec![1, 2, 1], vec![127u8; 2]),
        ]);
        let views = ShardViews::new([&buf[..]]).unwrap();
        let mut tensors = HashMap::new();
        let skip_down = |key: &str| key.contains(MIXTRAL_DOWN_PROJ);
        load_mxfp4_expert_tensors(&views, &[], &skip_down, &mut tensors).unwrap();

        let gate = mxfp4_expert_key("layers.0", 0, MIXTRAL_GATE_PROJ);
        let up = mxfp4_expert_key("layers.0", 0, MIXTRAL_UP_PROJ);
        assert!(tensors.contains_key(&gate), "missing gate key {gate}");
        assert!(tensors.contains_key(&up), "missing up key {up}");
        // in_features = groups * 32.
        assert_eq!(tensors[&gate].shape(), &[1, 32]);
        assert_eq!(tensors[&up].shape(), &[1, 32]);
    }

    /// Shards are cut by size, so a tensor's companions can be in the next one.
    #[test]
    fn companions_are_found_in_other_shards() {
        let packed = |fill| (Dtype::U8, vec![1usize, 2, 1, 16], vec![fill; 32]);
        let scales = || (Dtype::U8, vec![1usize, 2, 1], vec![127u8; 2]);
        let named = |n: &'static str, (d, s, b): (Dtype, Vec<usize>, Vec<u8>)| (n, d, s, b);
        let first = st_bytes(vec![
            named("layers.0.mlp.experts.gate_up_proj_blocks", packed(0x21)),
            named("layers.0.mlp.experts.down_proj_scales", scales()),
        ]);
        let second = st_bytes(vec![
            named("layers.0.mlp.experts.gate_up_proj_scales", scales()),
            named("layers.0.mlp.experts.down_proj_blocks", packed(0x43)),
        ]);
        let views = ShardViews::new([&first[..], &second[..]]).unwrap();
        let mut tensors = HashMap::new();
        load_mxfp4_expert_tensors(&views, &[], &never_skip(), &mut tensors).unwrap();
        for projection in [MIXTRAL_GATE_PROJ, MIXTRAL_UP_PROJ, MIXTRAL_DOWN_PROJ] {
            let key = mxfp4_expert_key("layers.0", 0, projection);
            assert!(tensors.contains_key(&key), "missing {key}");
        }

        let w = "layers.0.ffn.experts.0.w1.weight";
        let s = "layers.0.ffn.experts.0.w1.scale";
        let first = st_bytes(vec![(w, Dtype::I8, vec![2, 16], vec![0x21u8; 32])]);
        let second = st_bytes(vec![(s, Dtype::F8_E8M0, vec![2, 1], vec![127u8; 2])]);
        let views = ShardViews::new([&first[..], &second[..]]).unwrap();
        let mut tensors = HashMap::new();
        dequantize_per_expert_mxfp4(&views, &[], &never_skip(), &mut tensors).unwrap();
        assert_eq!(tensors[w].shape(), &[2, 32]);
    }

    /// A walk-only load drops the experts; it must not pay for them, nor fail
    /// on them.
    #[test]
    fn v4_skipped_experts_are_consumed_without_being_decoded() {
        let w = "layers.0.ffn.experts.0.w1.weight";
        let buf = st_bytes(vec![(w, Dtype::I8, vec![2, 16], vec![0x21u8; 32])]);
        let views = ShardViews::new([&buf[..]]).unwrap();
        let mut tensors = HashMap::new();
        let consumed = dequantize_per_expert_mxfp4(&views, &[], &|_: &str| true, &mut tensors);
        assert!(consumed.unwrap().contains(w));
        assert!(tensors.is_empty());
    }
}
