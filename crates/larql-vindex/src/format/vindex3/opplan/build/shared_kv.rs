//! Closure and construction for a layer that reads another layer's K/V.

use std::collections::BTreeMap;

use super::super::super::graph::policy::{AttentionLayerPolicy, LayerOperator};
use super::super::super::graph::roles::OperandRole;
use super::super::super::graph::surface::AttentionSurface;
use super::super::shared_kv::{QueryNormOp, SharedKvOp};
use super::super::{ClosureDefect, OperandRef};
use super::absent::StackGeometry;

const REQUIRED_BY: &str = "attention over another layer's keys and values (kv_source)";

/// Hold a reader to its source. Rows made under another geometry or position
/// policy would give numbers, not an error, so each is compared here.
pub(super) fn check_kv_source(
    component: &str,
    layer: usize,
    table: &[AttentionLayerPolicy],
    attn: Option<&AttentionSurface>,
    geometry: &dyn Fn(usize) -> StackGeometry,
    defects: &mut Vec<ClosureDefect>,
) {
    let reader = &table[layer];
    let Some(source) = reader.kv_producer() else {
        return;
    };
    let mut refuse = |why: String| {
        defects.push(ClosureDefect::UnjudgedSemantic {
            component: component.to_string(),
            fact: format!("layer {layer} reads the keys and values of layer {source}, {why}"),
            required_by: REQUIRED_BY.to_string(),
        })
    };
    if source >= layer {
        return refuse("which has not run yet".to_string());
    }
    let owner = &table[source];
    if owner.kv_producer().is_some() {
        return refuse("which computes none of its own".to_string());
    }
    if reader.operator != LayerOperator::Softmax || owner.operator != LayerOperator::Softmax {
        return refuse("and one of the two keeps no K/V rows".to_string());
    }
    if (reader.span, reader.window) != (owner.span, owner.window) {
        return refuse("under a different span or window".to_string());
    }
    if reader.position != owner.position {
        return refuse("under a different position policy".to_string());
    }
    let (own, theirs) = (geometry(layer), geometry(source));
    if (own.num_kv_heads, own.head_dim) != (theirs.num_kv_heads, theirs.head_dim) {
        return refuse("under a different head geometry".to_string());
    }
    if reader.v_from_k {
        return refuse("and also declares its own V to be its K projection".to_string());
    }
    let judged_beside = attn.is_some_and(|a| {
        a.output_gate.is_some()
            || a.parameter_free_qk_norm.q
            || a.sinks.is_some()
            || a.attention_bias == Some(true)
            || a.qkv_bias == Some(true)
            || a.output_bias == Some(true)
    });
    if judged_beside {
        refuse("beside an output gate, sinks, biases or a weightless query norm, which no reference describes".to_string());
    }
}

/// Everything construction reads for one layer.
pub(super) struct SharedKvInputs<'a, T> {
    pub(super) source: usize,
    pub(super) policy: &'a AttentionLayerPolicy,
    pub(super) surface: &'a AttentionSurface,
    pub(super) geometry: StackGeometry,
    pub(super) slot: &'a BTreeMap<OperandRole, T>,
    pub(super) operand: &'a dyn Fn(&T) -> OperandRef,
    pub(super) retained: Vec<String>,
}

pub(super) fn shared_kv_op<T>(i: SharedKvInputs<'_, T>) -> SharedKvOp {
    let get = |role: OperandRole| {
        (i.operand)(
            i.slot
                .get(&role)
                .expect("closure requires a reading layer's query and output projections"),
        )
    };
    let a = i.surface;
    SharedKvOp {
        source: i.source,
        num_q_heads: i.geometry.num_q_heads,
        num_kv_heads: i.geometry.num_kv_heads,
        head_dim: i.geometry.head_dim,
        query_scale: a.query_scale,
        score_scale: a.score_scale,
        logit_softcapping: a.logit_softcapping,
        span: i
            .policy
            .span
            .expect("closure holds the reader to a softmax source, which has a span"),
        window: i.policy.window,
        position: i.policy.position,
        q_norm: i
            .slot
            .get(&OperandRole::AttnQNorm)
            .map(|weight| QueryNormOp {
                scope: a.qk_norm_scope,
                weight_offset: a.qk_norm_weight_offset,
                weight: (i.operand)(weight),
            }),
        q: get(OperandRole::AttnQ),
        o: get(OperandRole::AttnO),
        retained: i.retained,
    }
}
