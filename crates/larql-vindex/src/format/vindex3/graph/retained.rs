//! Which of a stack's tensors the graph itself makes unreachable.

use larql_models::inventory::ArchitectureInventory;

use super::object::{LogicalObject, RetainedReason, RetainedTensor};
use super::policy::AttentionLayerPolicy;
use super::roles::{classify_stack_tensor_on, OperandRole};

/// What a layer reading another layer's keys and values never runs.
pub(crate) const SHADOWED_BY_KV_SOURCE: [OperandRole; 3] = [
    OperandRole::AttnK,
    OperandRole::AttnV,
    OperandRole::AttnKNorm,
];

/// Why `tensor` cannot be reached under `table`, or `None` when it can.
pub(crate) fn unreachable_reason(
    tensor: &str,
    table: &[AttentionLayerPolicy],
) -> Option<RetainedReason> {
    let (index, _) = tensor.split_once('.')?;
    let policy = table.get(index.parse::<usize>().ok()?)?;
    policy.kv_producer()?;
    let (layer, role) = classify_stack_tensor_on(tensor, policy.operator)?;
    SHADOWED_BY_KV_SOURCE
        .contains(&role)
        .then_some(RetainedReason::ShadowedByKvSource { layer })
}

/// The tensors of `stack` its component's attention table makes
/// unreachable, by name.
pub(super) fn retained_tensors(
    inventory: &ArchitectureInventory,
    stack: &LogicalObject,
    table: &[AttentionLayerPolicy],
) -> Vec<RetainedTensor> {
    let mut retained: Vec<RetainedTensor> = stack
        .source_bindings
        .iter()
        .flat_map(|binding| {
            inventory.tensors.tensors.iter().filter_map(|t| {
                let name = t.name.strip_prefix(&binding.tensor_prefix)?;
                let tensor = name.strip_prefix('.')?;
                Some(RetainedTensor {
                    reason: unreachable_reason(tensor, table)?,
                    tensor: tensor.to_string(),
                })
            })
        })
        .collect();
    retained.sort_by(|a, b| a.tensor.cmp(&b.tensor));
    retained
}
