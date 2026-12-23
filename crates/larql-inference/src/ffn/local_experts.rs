//! The expert operands a model holds itself, or a refusal naming what is
//! missing.
//!
//! Absence has two meanings. A dense layer of a MoE model has no experts and
//! contributes nothing. A layer that declares a router and whose experts the
//! vindex does not carry is an incomplete model: running it without them
//! returns fluent output from a different one.

use larql_compute::pipeline_layer::build_moe_weights;
use larql_compute::MoeLayerWeights;
use larql_models::ModelWeights;

use super::MoeBackendError;

/// Fused gate and up rows per hidden feature.
const GATE_UP_ROWS: usize = 2;

/// `layer`'s expert operands. `Ok(None)` only for a layer that declares no
/// router.
pub(crate) fn local_expert_weights(
    weights: &ModelWeights,
    layer: usize,
) -> Result<Option<MoeLayerWeights<'_>>, MoeBackendError> {
    let arch = &*weights.arch;
    let missing = |detail: String| MoeBackendError::MissingExperts { layer, detail };
    match build_moe_weights(weights, arch, layer)? {
        Some(moe) => refuse_short_expert(moe, weights.hidden_size)
            .map(Some)
            .map_err(missing),
        None if arch.moe_router_key(layer).is_none() => Ok(None),
        None => Err(missing(
            "its router or expert store is absent or incomplete".into(),
        )),
    }
}

/// `moe`, unless an expert's bytes cannot hold its declared matrices. The
/// kernels skip such an expert, which reads as a zero contribution.
fn refuse_short_expert(
    moe: MoeLayerWeights<'_>,
    hidden: usize,
) -> Result<MoeLayerWeights<'_>, String> {
    let format = moe.expert_data_format;
    let bytes = |rows: usize, cols: usize| format.packed_matrix_bytes(rows, cols).unwrap_or(0);
    let gate_up = bytes(
        GATE_UP_ROWS * moe.intermediate_size,
        moe.gate_up_cols(hidden),
    );
    let down = bytes(hidden, moe.inter_padded());
    let short_expert = (0..moe.num_experts).find(|&expert| {
        let short = |table: &[&[u8]], want: usize| table.get(expert).is_none_or(|b| b.len() < want);
        short(&moe.experts_gate_up, gate_up) || short(&moe.experts_down, down)
    });
    match short_expert {
        Some(expert) => Err(format!("expert {expert} is shorter than its shape")),
        None => Ok(moe),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::{make_test_gemma4_moe_weights, make_test_q4k_weights};

    #[test]
    fn a_complete_layer_resolves() {
        let weights = make_test_gemma4_moe_weights();
        assert!(local_expert_weights(&weights, 0).unwrap().is_some());
    }

    #[test]
    fn a_layer_that_declares_no_router_has_no_experts() {
        let weights = make_test_q4k_weights();
        assert!(local_expert_weights(&weights, 0).unwrap().is_none());
    }

    #[test]
    fn missing_expert_bytes_are_refused_by_layer() {
        let mut weights = make_test_gemma4_moe_weights();
        weights.raw_bytes.clear();
        let Err(error) = local_expert_weights(&weights, 1) else {
            panic!("the experts are gone");
        };
        assert!(error.to_string().contains("layer 1"), "{error}");
    }

    #[test]
    fn a_missing_router_is_refused() {
        let mut weights = make_test_gemma4_moe_weights();
        let key = weights.arch.moe_router_key(0).unwrap();
        weights.vectors.remove(&key).expect("the fixture has it");
        assert!(local_expert_weights(&weights, 0).is_err());
    }

    #[test]
    fn a_truncated_expert_is_refused_by_number() {
        let weights = make_test_gemma4_moe_weights();
        let mut moe = local_expert_weights(&weights, 0).unwrap().unwrap();
        // The fixture is BF16, whose slices are cut by stride. Declare a block
        // format so the byte count has something to disagree with.
        moe.expert_data_format = larql_compute::QuantFormat::Q4_K;
        let block = vec![0u8; 1 << 20];
        moe.experts_gate_up = vec![&block; moe.num_experts];
        moe.experts_down = vec![&block; moe.num_experts];
        let Ok(mut moe) = refuse_short_expert(moe, weights.hidden_size) else {
            panic!("every expert is whole");
        };
        moe.experts_down[1] = &block[..10];
        let Err(detail) = refuse_short_expert(moe, weights.hidden_size) else {
            panic!("expert 1 is cut short");
        };
        assert!(detail.contains("expert 1"), "{detail}");
    }
}
