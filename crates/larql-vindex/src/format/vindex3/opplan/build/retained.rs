//! Tensors the container keeps and no operation may read.

use std::collections::{BTreeMap, BTreeSet};

use super::super::super::encode::segment::SegmentTensor;
use super::super::super::graph::object::{LogicalObject, ObjectKind, RetainedReason};
use super::super::super::graph::policy::AttentionLayerPolicy;
use super::super::super::graph::retained::unreachable_reason;
use super::super::ClosureDefect;

/// Hold a stack's retained list to what its attention table makes
/// unreachable, in both directions.
pub(super) fn check_retained<'a>(
    stack: &LogicalObject,
    tensors: impl Iterator<Item = &'a str>,
    table: &[AttentionLayerPolicy],
    defects: &mut Vec<ClosureDefect>,
) {
    let names: BTreeSet<&str> = tensors.collect();
    let reads_own_kv = |tensor: &str| {
        tensor
            .split_once('.')
            .and_then(|(index, _)| table.get(index.parse::<usize>().ok()?))
            .is_some_and(|policy| policy.kv_producer().is_none())
    };
    for kept in &stack.retained {
        let (object, tensor) = (stack.id.clone(), kept.tensor.clone());
        if names.contains(tensor.as_str()) && reads_own_kv(&tensor) {
            defects.push(ClosureDefect::RetainedTensorBound { object, tensor });
        } else if !names.contains(tensor.as_str())
            || unreachable_reason(&tensor, table) != Some(kept.reason)
        {
            defects.push(ClosureDefect::RetainedWithoutReason { object, tensor });
        }
    }
    for name in names {
        if unreachable_reason(name, table).is_some() && !stack.retains(name) {
            defects.push(ClosureDefect::RetainedWithoutReason {
                object: stack.id.clone(),
                tensor: name.to_string(),
            });
        }
    }
}

/// The names kept for `layer`.
pub(super) fn retained_in(
    tables: &BTreeMap<ObjectKind, (&LogicalObject, Vec<SegmentTensor>)>,
    layer: usize,
) -> Vec<String> {
    let kept = tables
        .get(&ObjectKind::DecoderStack)
        .map(|(o, _)| &o.retained);
    kept.into_iter()
        .flatten()
        .filter(|t| t.reason == RetainedReason::ShadowedByKvSource { layer })
        .map(|t| t.tensor.clone())
        .collect()
}
