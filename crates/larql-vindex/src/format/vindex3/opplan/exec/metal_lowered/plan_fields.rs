//! What the plan declares and this lowering has no slot for.
//!
//! Every op struct is destructured without `..`, so a field added to the
//! plan does not compile here until someone says whether the lowering
//! executes it. A field bound to `_` is one the lowering reads elsewhere,
//! or one another refusal owns; the comment beside it says which. The
//! interpreters execute all of the facts refused below, so dropping one
//! gives finite, plausible, wrong logits.

use larql_models::config::{
    EmbeddingNorm, NormType, PositionPolicy, QkNormScope, RotaryFrequencyBasis,
};
use larql_models::{ExpertRoutingPolicy, MoeRouterKind};

use crate::error::VindexError;
use crate::format::vindex3::opplan::exec::kernels::partial_rotary_slice;
use crate::format::vindex3::opplan::{
    AttentionOp, ComponentOpPlan, EmbeddingOp, FfnOp, HybridFfnOp, LayerFfn, LayerPlan, NormOp,
    OutputOp, QkNormOp, RoutedFfnOp,
};

/// The weight offset the descriptor MoE path applies to its own input norm:
/// it has no slot for another.
const ROUTED_NORM_WEIGHT_OFFSET: f32 = 0.0;
/// Coordinates one rotary frequency turns.
const ROTATED_PAIR: usize = 2;
/// A routed sum multiplied by this is the sum itself.
const UNSCALED_BRANCH: f32 = 1.0;

/// Refuse a plan carrying any fact this lowering would drop.
pub(super) fn refuse_unlowered_fields(plan: &ComponentOpPlan) -> Result<(), VindexError> {
    let ComponentOpPlan {
        component: _,
        residual_topology,
        embedding,
        layers,
        // Every fact of it is read by `resident_norm`.
        final_norm: _,
        hyper_connection_head,
        attention_residual_exit,
        output,
        layer_inputs,
    } = plan;
    if layer_inputs.is_some() {
        return Err(refusal(
            "the plan",
            "a per-token input stream read by every layer, which no step computes",
        ));
    }
    if !residual_topology.is_single_stream()
        || hyper_connection_head.is_some()
        || attention_residual_exit.is_some()
    {
        return Err(refusal(
            "the plan",
            &format!("a {residual_topology:?} residual topology, not a single stream"),
        ));
    }
    if embedding.as_ref().is_some_and(|e| e.projection.is_some()) {
        return Err(refusal(
            "the embedding",
            "a projection to the stack's width, which the embed step does not apply",
        ));
    }
    if let Some(EmbeddingOp {
        table: _,
        // Refused above.
        projection: _,
        norm:
            Some(EmbeddingNorm {
                kind,
                // Read by the host embed.
                eps: _,
                // Its operands are refused below.
                affine: _,
            }),
        norm_operands,
        scale: _,
        vocab_size: _,
        // Loaded in `new`; a position past its last row is refused by the
        // step that would run it.
        position: _,
    }) = embedding
    {
        rms_only("the embedding norm", *kind)?;
        if norm_operands.is_some() {
            return Err(refusal(
                "the embedding norm",
                "a learned weight and bias, which the embed step does not read",
            ));
        }
    }
    if let Some(OutputOp {
        projection: _,
        input_projection,
        bias,
        multiplier: _,
        softcapping: _,
    }) = output
    {
        if input_projection.is_some() {
            return Err(refusal(
                "the output head",
                "a projection of its input, which the head step does not apply",
            ));
        }
        if bias.is_some() {
            return Err(refusal(
                "the output head",
                "a bias on the logits, which the head step does not add",
            ));
        }
    }
    layers.iter().try_for_each(refuse_layer)
}

fn refuse_layer(layer: &LayerPlan) -> Result<(), VindexError> {
    let LayerPlan {
        layer: index,
        // Every fact of these is read by `resident_norm`.
        pre_attention_norm: _,
        post_attention_norm,
        // The Q/K norm's epsilon.
        declared_norm_eps: _,
        attention,
        pre_ffn_norm,
        ffn,
        post_ffn_norm,
        // Read by the encoder; its unsupported pairings are refused in `new`.
        layer_scale: _,
        // Refused with the plan's stream.
        layer_input: _,
        residual_scale: _,
        hyper_connection,
        attention_residual,
        // Read by the encoder, and `carrier_norms` by `resident_norm`; the
        // pairings they have no arm for are refused below, the order
        // through `block_departure`.
        sublayer_order: _,
        carrier_norms,
        // The planner's closure count, not an operation.
        operands_accounted: _,
        operands_present: _,
    } = layer;
    let at = |what: &str| format!("layer {index}{what}");
    if hyper_connection.is_some() || attention_residual.is_some() {
        return Err(refusal(
            &at(""),
            "a residual site other than plain addition",
        ));
    }
    // Both of the other FFN forms read and write one residual stream inside
    // their own encode.
    if let (Some(departure), Some(LayerFfn::Routed(_) | LayerFfn::Hybrid(_))) =
        (layer.block_departure(), ffn)
    {
        return Err(refusal(
            &at(""),
            &format!("a routed or hybrid FFN in a block that {departure}"),
        ));
    }
    // One post-norm slot per branch, with one site.
    if carrier_norms.is_some() && (post_attention_norm.is_some() || post_ffn_norm.is_some()) {
        return Err(refusal(
            &at(""),
            "a norm on a branch output beside one on the residual stream",
        ));
    }
    if let Some(op) = attention.softmax() {
        refuse_attention(&at(""), op)?;
    }
    match ffn {
        Some(LayerFfn::Routed(op)) => {
            refuse_routed(&at(""), op)?;
            // The served MoE block owns its residual add, so nothing can be
            // applied between the expert sum and that add.
            if post_ffn_norm.is_some() {
                return Err(refusal(&at(""), "a post-FFN norm on a routed FFN"));
            }
            // It rides the served MoE encode, whose own input norm is RMS.
            if let Some(norm) = pre_ffn_norm {
                plain_rms(&at("'s pre-FFN norm"), norm)?;
                if norm.weight_offset != ROUTED_NORM_WEIGHT_OFFSET {
                    return Err(refusal(
                        &at(""),
                        &format!(
                            "a pre-FFN norm weight offset of {} on a routed FFN",
                            norm.weight_offset
                        ),
                    ));
                }
            }
            Ok(())
        }
        Some(LayerFfn::Hybrid(op)) => {
            if let Some(norm) = pre_ffn_norm {
                plain_rms(&at("'s pre-FFN norm"), norm)?;
            }
            refuse_hybrid(&at(""), op)
        }
        Some(LayerFfn::Dense(op)) => refuse_dense(&at(""), op),
        None => Ok(()),
    }
}

fn refuse_dense(at: &str, op: &FfnOp) -> Result<(), VindexError> {
    let FfnOp {
        intermediate_size: _,
        // The pair is checked in `new`, against the kernels there are.
        activation: _,
        gate_policy: _,
        gate,
        up: _,
        down: _,
        up_bias,
        down_bias: _,
    } = op;
    // The production interpreter refuses it too: the form is not judged.
    if gate.is_some() && up_bias.is_some() {
        return Err(refusal(at, "an up-projection bias on a gated FFN"));
    }
    Ok(())
}

fn refuse_attention(at: &str, op: &AttentionOp) -> Result<(), VindexError> {
    let AttentionOp {
        num_q_heads: _,
        num_kv_heads: _,
        head_dim,
        query_scale: _,
        score_scale: _,
        logit_softcapping: _,
        span: _,
        window: _,
        position,
        qk_norm,
        parameter_free_qk_norm: _,
        q: _,
        k: _,
        v: _,
        // The plan's `v` names the K operand on such a layer.
        v_from_k: _,
        o: _,
        // Its source is checked by `refuse_unlowered_gate_source`.
        output_gate: _,
        q_bias: _,
        k_bias: _,
        v_bias: _,
        o_bias: _,
        sinks: _,
    } = op;
    if let PositionPolicy::Relative { .. } = position {
        return Err(refusal(at, &format!("a relative position: {position:?}")));
    }
    if let PositionPolicy::InterleavedRope { rotary_dim, .. } = position {
        return Err(refusal(
            at,
            &format!(
                "an interleaved rotary: adjacent pairs over {rotary_dim} dimensions, where the \
                 kernel pairs across half the width"
            ),
        ));
    }
    if *position == PositionPolicy::Alibi {
        return Err(refusal(at, "ALiBi: a per-head distance bias on the scores"));
    }
    if let PositionPolicy::PartialRope {
        rotary_fraction,
        basis: RotaryFrequencyBasis::RotaryWidth,
        ..
    } = position
    {
        let width = partial_rotary_slice(*head_dim, *rotary_fraction);
        if width < ROTATED_PAIR {
            return Err(refusal(
                at,
                &format!("a rotary block of width {width}, which rotates nothing"),
            ));
        }
    }
    if let Some(QkNormOp {
        scope: QkNormScope::FullProjection,
        weight_offset: _,
        q: _,
        k: _,
    }) = qk_norm
    {
        return Err(refusal(
            at,
            "a Q/K norm over the full projection (the kernel norms each head on its own)",
        ));
    }
    Ok(())
}

/// What neither routed arm expresses, pure or hybrid.
fn refuse_routed(at: &str, op: &RoutedFfnOp) -> Result<(), VindexError> {
    let RoutedFfnOp {
        experts: _,
        top_k: _,
        expert_intermediate_size: _,
        router_kind,
        routing_policy,
        // Read through `executed_branch_scale` below.
        branch_scale: _,
        activation: _,
        gate_policy: _,
        expert_format: _,
        gate_up_layout: _,
        router: _,
        router_bias: _,
        // The conditioning of the one router kind that has it, which
        // `build_ffn` refuses outside the hybrid arm.
        router_scale: _,
        router_per_expert_scale: _,
        router_norm_eps: _,
        bank: _,
        shared,
        // Refused by `build_routed`, which names the bottleneck.
        latent: _,
    } = op;
    if shared.is_some() {
        return Err(refusal(at, "a shared expert beside the routed ones"));
    }
    let scale = op.executed_branch_scale();
    if scale != UNSCALED_BRANCH {
        return Err(refusal(at, &format!("a routed branch scale of {scale}")));
    }
    // The descriptor path takes its denominator from the router kind alone.
    let normalised_by_kind = match router_kind {
        MoeRouterKind::TopKSoftmax => ExpertRoutingPolicy::SoftmaxThenSelect,
        MoeRouterKind::TopKThenSoftmax => ExpertRoutingPolicy::NormalisedOverSelected,
        // One rule whatever the policy says; and a kind with no policy here,
        // which `build_routed` refuses.
        MoeRouterKind::TopKRenormScaled | MoeRouterKind::Sigmoid => *routing_policy,
    };
    if *routing_policy != normalised_by_kind {
        return Err(refusal(
            at,
            &format!("a {router_kind:?} router whose weights are {routing_policy:?}"),
        ));
    }
    Ok(())
}

fn refuse_hybrid(at: &str, op: &HybridFfnOp) -> Result<(), VindexError> {
    let HybridFfnOp {
        dense,
        routed,
        pre_experts_norm,
        post_dense_norm,
        post_experts_norm,
    } = op;
    refuse_routed(at, routed)?;
    refuse_dense(at, dense)?;
    if dense.up_bias.is_some() || dense.down_bias.is_some() {
        return Err(refusal(
            at,
            "projection biases on a hybrid FFN's dense half",
        ));
    }
    if routed.router_bias.is_some() {
        return Err(refusal(at, "a router bias on a hybrid FFN"));
    }
    // One epsilon and one offset serve all three branch norms and the
    // router's own.
    let branch = format!("{at}'s pre-experts norm");
    plain_rms(&branch, pre_experts_norm)?;
    for (norm, site) in [
        (post_dense_norm, "post-dense norm"),
        (post_experts_norm, "post-experts norm"),
    ] {
        let site = format!("{at}'s {site}");
        plain_rms(&site, norm)?;
        same_eps(
            &site,
            norm.eps,
            "the pre-experts norm's",
            pre_experts_norm.eps,
        )?;
        if norm.weight_offset != pre_experts_norm.weight_offset {
            return Err(refusal(
                &site,
                &format!(
                    "a weight offset of {} beside the pre-experts norm's {}",
                    norm.weight_offset, pre_experts_norm.weight_offset
                ),
            ));
        }
    }
    if let Some(eps) = routed.router_norm_eps {
        same_eps(
            &format!("{at}'s router norm"),
            eps,
            "the pre-experts norm's",
            pre_experts_norm.eps,
        )?;
    }
    Ok(())
}

/// A norm at a site whose encoder runs only the bias-free RMS form.
fn plain_rms(site: &str, norm: &NormOp) -> Result<(), VindexError> {
    let NormOp {
        kind,
        eps: _,
        weight_offset: _,
        weight: _,
        bias,
    } = norm;
    rms_only(site, *kind)?;
    match bias {
        Some(_) => Err(refusal(site, "a norm bias")),
        None => Ok(()),
    }
}

fn rms_only(site: &str, kind: NormType) -> Result<(), VindexError> {
    match kind {
        NormType::RmsNorm => Ok(()),
        NormType::LayerNorm => Err(refusal(site, "a LayerNorm (the kernel is RMS)")),
    }
}

/// Two epsilons the encoder binds as one. Compared as the f32 the kernel
/// reads.
fn same_eps(site: &str, eps: f64, other: &str, other_eps: f64) -> Result<(), VindexError> {
    if eps as f32 == other_eps as f32 {
        return Ok(());
    }
    Err(refusal(
        site,
        &format!("an epsilon of {eps} beside {other} {other_eps}, where the kernel binds one"),
    ))
}

fn refusal(site: &str, what: &str) -> VindexError {
    VindexError::Parse(format!(
        "{site} declares {what}, which the Metal lowering does not express; run this container \
         on the `production` backend instead"
    ))
}
