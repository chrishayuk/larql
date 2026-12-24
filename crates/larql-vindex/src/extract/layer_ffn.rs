//! Which source tensors hold one layer's FFN — asked once, answered the same
//! way for the in-memory build, the streaming build and their preflight.
//!
//! A layer whose FFN tensors do not resolve is an error. Skipping it used to
//! produce an index with fewer layers than the model, or expert rows shifted
//! onto the wrong expert, and nothing downstream could tell.

use larql_models::{ExpertFormat, FfnType, ModelArchitecture};

use crate::error::VindexError;

/// The part an FFN matrix plays, independent of what a family calls it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FfnRole {
    /// Rows are the directions a feature responds to: the gate of a gated
    /// FFN, the up projection of a standard one.
    Input,
    /// The up projection itself, needed when FFN weights are written.
    Up,
    /// Columns are the directions a feature writes.
    Output,
}

/// Where one layer keeps the matrix for a role.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum LayerFfn {
    /// One matrix for the layer.
    Dense(String),
    /// One matrix per routed expert, in expert order, none absent.
    Experts(Vec<String>),
    /// All experts fused into an MXFP4 blocks/scales pair.
    PackedMxfp4 { blocks: String, scales: String },
    /// Experts stacked in one tensor and no dense matrix beside them. The
    /// expert store carries this layer; there is no per-feature row to index.
    PackedOnly(String),
}

/// Resolve `role` for `layer`. `has` answers whether the source holds a
/// tensor under an architecture key.
pub(super) fn resolve(
    arch: &dyn ModelArchitecture,
    layer: usize,
    role: FfnRole,
    has: &dyn Fn(&str) -> bool,
) -> Result<LayerFfn, VindexError> {
    let dense = dense_key(arch, layer, role);
    let num_experts = arch.num_experts();
    if !arch.is_moe() || num_experts == 0 {
        return if has(&dense) {
            Ok(LayerFfn::Dense(dense))
        } else {
            Err(VindexError::MissingTensor(dense))
        };
    }

    // An MoE layer may be stored several ways, and a model may open with
    // dense layers before its first routed one. What the layer actually
    // carries decides; only a layer carrying none of them is missing.
    let first_named = match arch.expert_format() {
        ExpertFormat::PackedBF16 => {
            // The dense branch wins where both exist (hybrid MoE): it is
            // what walk routing consults.
            if has(&dense) {
                return Ok(LayerFfn::Dense(dense));
            }
            let packed = match role {
                FfnRole::Input | FfnRole::Up => arch.packed_experts_gate_up_key(layer),
                FfnRole::Output => arch.packed_experts_down_key(layer),
            };
            match packed {
                Some(key) if !arch.is_hybrid_moe() && has(&key) => {
                    return Ok(LayerFfn::PackedOnly(key))
                }
                Some(key) if !arch.is_hybrid_moe() => Some(key),
                _ => Some(dense.clone()),
            }
        }
        ExpertFormat::PackedMxfp4 => match mxfp4_keys(arch, layer, role) {
            Some((blocks, scales)) if has(&blocks) && has(&scales) => {
                return Ok(LayerFfn::PackedMxfp4 { blocks, scales })
            }
            Some((blocks, scales)) if has(&blocks) => Some(scales),
            Some((blocks, _)) => Some(blocks),
            None => None,
        },
        ExpertFormat::PerExpert => None,
    };

    let experts: Option<Vec<String>> = (0..num_experts)
        .map(|expert| expert_key(arch, layer, expert, role))
        .collect();
    let experts = experts.unwrap_or_default();
    match experts.iter().find(|key| !has(key)) {
        None if !experts.is_empty() => Ok(LayerFfn::Experts(experts)),
        Some(absent) if experts.iter().any(|key| has(key)) => {
            // A partial expert set would shift every later expert's rows.
            Err(VindexError::MissingTensor(absent.clone()))
        }
        first_absent => {
            if has(&dense) {
                return Ok(LayerFfn::Dense(dense));
            }
            Err(VindexError::MissingTensor(
                first_named
                    .or_else(|| first_absent.cloned())
                    .unwrap_or(dense),
            ))
        }
    }
}

/// The always-on shared expert's matrix, for a layer that has routed experts.
/// `None` when the model has none; an error when the config declares one and
/// the checkpoint does not carry it.
pub(super) fn shared_expert(
    arch: &dyn ModelArchitecture,
    layer: usize,
    role: FfnRole,
    has: &dyn Fn(&str) -> bool,
) -> Result<Option<String>, VindexError> {
    let key = match role {
        FfnRole::Input => arch.shared_expert_gate_key(layer),
        FfnRole::Up => arch.shared_expert_up_key(layer),
        FfnRole::Output => arch.shared_expert_down_key(layer),
    };
    let Some(key) = key else { return Ok(None) };
    if has(&key) {
        return Ok(Some(key));
    }
    // A family may name the key while its config declares no shared expert,
    // so only the declaration makes the tensor required.
    let config = arch.config();
    let declared = config.num_shared_experts.is_some_and(|n| n > 0)
        || config
            .shared_expert_intermediate_size
            .is_some_and(|n| n > 0);
    if declared {
        return Err(VindexError::MissingTensor(key));
    }
    Ok(None)
}

/// Check every layer's FFN tensors before anything is written, so an
/// incomplete checkpoint leaves no half-built vindex behind.
pub(super) fn require_all(
    arch: &dyn ModelArchitecture,
    num_layers: usize,
    writes_ffn_weights: bool,
    has: &dyn Fn(&str) -> bool,
) -> Result<(), VindexError> {
    for layer in 0..num_layers {
        resolve(arch, layer, FfnRole::Input, has)?;
        resolve(arch, layer, FfnRole::Output, has)?;
        if writes_ffn_weights {
            resolve(arch, layer, FfnRole::Up, has)?;
        }
    }
    Ok(())
}

fn dense_key(arch: &dyn ModelArchitecture, layer: usize, role: FfnRole) -> String {
    match (role, arch.ffn_type()) {
        (FfnRole::Input, FfnType::Gated) => arch.ffn_gate_key(layer),
        (FfnRole::Input, FfnType::Standard) | (FfnRole::Up, _) => arch.ffn_up_key(layer),
        (FfnRole::Output, _) => arch.ffn_down_key(layer),
    }
}

fn expert_key(
    arch: &dyn ModelArchitecture,
    layer: usize,
    expert: usize,
    role: FfnRole,
) -> Option<String> {
    match role {
        FfnRole::Input => arch.expert_ffn_gate_key(layer, expert),
        FfnRole::Up => arch.expert_ffn_up_key(layer, expert),
        FfnRole::Output => arch.expert_ffn_down_key(layer, expert),
    }
}

fn mxfp4_keys(
    arch: &dyn ModelArchitecture,
    layer: usize,
    role: FfnRole,
) -> Option<(String, String)> {
    match role {
        FfnRole::Input | FfnRole::Up => arch
            .packed_gate_up_blocks_key(layer)
            .zip(arch.packed_gate_up_scales_key(layer)),
        FfnRole::Output => arch
            .packed_down_blocks_key(layer)
            .zip(arch.packed_down_scales_key(layer)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    const LAYER: usize = 0;
    const EXPERTS: usize = 3;

    fn arch(model_type: &str, extra: serde_json::Value) -> Box<dyn ModelArchitecture> {
        let mut config = serde_json::json!({
            "model_type": model_type,
            "hidden_size": 8,
            "num_hidden_layers": 1,
            "intermediate_size": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "vocab_size": 16,
        });
        let fields = config.as_object_mut().unwrap();
        fields.extend(extra.as_object().unwrap().clone());
        larql_models::detect_from_json(&config)
    }

    fn mixtral() -> Box<dyn ModelArchitecture> {
        arch(
            "mixtral",
            serde_json::json!({"num_local_experts": EXPERTS, "num_experts_per_tok": 1}),
        )
    }

    fn holding(keys: &[String]) -> impl Fn(&str) -> bool {
        let keys: HashSet<String> = keys.iter().cloned().collect();
        move |key: &str| keys.contains(key)
    }

    fn missing(result: Result<LayerFfn, VindexError>) -> String {
        match result.unwrap_err() {
            VindexError::MissingTensor(key) => key,
            other => panic!("expected MissingTensor, got {other}"),
        }
    }

    #[test]
    fn a_standard_ffn_answers_input_with_its_up_projection() {
        let arch = arch("starcoder2", serde_json::json!({}));
        let up = arch.ffn_up_key(LAYER);
        let has = holding(std::slice::from_ref(&up));
        assert_eq!(
            resolve(&*arch, LAYER, FfnRole::Input, &has).unwrap(),
            LayerFfn::Dense(up)
        );
        assert_eq!(
            missing(resolve(&*arch, LAYER, FfnRole::Output, &has)),
            arch.ffn_down_key(LAYER)
        );
    }

    #[test]
    fn a_partial_expert_set_names_the_absent_expert() {
        let arch = mixtral();
        let keys: Vec<String> = (0..EXPERTS)
            .map(|e| arch.expert_ffn_gate_key(LAYER, e).unwrap())
            .collect();
        assert_eq!(
            resolve(&*arch, LAYER, FfnRole::Input, &holding(&keys)).unwrap(),
            LayerFfn::Experts(keys.clone())
        );
        let partial = [keys[0].clone(), keys[2].clone()];
        assert_eq!(
            missing(resolve(&*arch, LAYER, FfnRole::Input, &holding(&partial))),
            keys[1]
        );
    }

    #[test]
    fn a_leading_dense_layer_of_an_moe_model_is_dense_not_missing() {
        let arch = mixtral();
        let dense = arch.ffn_gate_key(LAYER);
        assert_eq!(
            resolve(
                &*arch,
                LAYER,
                FfnRole::Input,
                &holding(std::slice::from_ref(&dense))
            )
            .unwrap(),
            LayerFfn::Dense(dense)
        );
        assert_eq!(
            missing(resolve(&*arch, LAYER, FfnRole::Input, &holding(&[]))),
            arch.expert_ffn_gate_key(LAYER, 0).unwrap()
        );
    }

    #[test]
    fn packed_mxfp4_needs_both_blocks_and_scales() {
        let arch = arch(
            "gpt_oss",
            serde_json::json!({"num_local_experts": EXPERTS, "num_experts_per_tok": 1}),
        );
        let blocks = arch.packed_down_blocks_key(LAYER).unwrap();
        let scales = arch.packed_down_scales_key(LAYER).unwrap();
        assert_eq!(
            resolve(
                &*arch,
                LAYER,
                FfnRole::Output,
                &holding(&[blocks.clone(), scales.clone()])
            )
            .unwrap(),
            LayerFfn::PackedMxfp4 {
                blocks: blocks.clone(),
                scales: scales.clone()
            }
        );
        assert_eq!(
            missing(resolve(
                &*arch,
                LAYER,
                FfnRole::Output,
                &holding(std::slice::from_ref(&blocks))
            )),
            scales
        );
        assert_eq!(
            missing(resolve(&*arch, LAYER, FfnRole::Output, &holding(&[]))),
            blocks
        );
    }

    #[test]
    fn stacked_experts_without_a_dense_branch_are_reported_as_packed_only() {
        let arch = arch(
            "granitemoe",
            serde_json::json!({"num_local_experts": EXPERTS, "num_experts_per_tok": 1}),
        );
        assert_eq!(arch.expert_format(), ExpertFormat::PackedBF16);
        assert!(!arch.is_hybrid_moe());
        let packed = arch.packed_experts_down_key(LAYER).unwrap();
        assert_eq!(
            resolve(
                &*arch,
                LAYER,
                FfnRole::Output,
                &holding(std::slice::from_ref(&packed))
            )
            .unwrap(),
            LayerFfn::PackedOnly(packed.clone())
        );
        assert_eq!(
            missing(resolve(&*arch, LAYER, FfnRole::Output, &holding(&[]))),
            packed
        );
    }

    #[test]
    fn a_declared_shared_expert_is_required_and_an_undeclared_one_is_not() {
        let declared = arch(
            "qwen2_moe",
            serde_json::json!({
                "num_experts": EXPERTS,
                "num_experts_per_tok": 1,
                "moe_intermediate_size": 4,
                "shared_expert_intermediate_size": 6,
            }),
        );
        let key = declared.shared_expert_up_key(LAYER).unwrap();
        let has = holding(std::slice::from_ref(&key));
        assert_eq!(
            shared_expert(&*declared, LAYER, FfnRole::Up, &has).unwrap(),
            Some(key)
        );
        assert!(shared_expert(&*declared, LAYER, FfnRole::Output, &holding(&[])).is_err());
        assert_eq!(
            shared_expert(&*mixtral(), LAYER, FfnRole::Input, &holding(&[])).unwrap(),
            None
        );
    }

    #[test]
    fn preflight_checks_up_projections_only_when_weights_are_written() {
        let arch = arch("llama", serde_json::json!({}));
        let has = holding(&[arch.ffn_gate_key(LAYER), arch.ffn_down_key(LAYER)]);
        require_all(&*arch, 1, false, &has).unwrap();
        assert!(require_all(&*arch, 1, true, &has).is_err());
    }
}
