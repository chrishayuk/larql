//! Every fact the interpreters execute and this lowering has no slot for is
//! refused by name. One mutation per fact, over plans that pass unmutated,
//! so each refusal is about that fact alone. None of this needs a device.

use larql_models::config::{
    EmbeddingNorm, NormType, PositionPolicy, QkNormScope, ResidualTopology,
};
use larql_models::{ExpertRoutingPolicy, MoeRouterKind};

use super::super::plan_fields::refuse_unlowered_fields;
use crate::format::vindex3::encode::encode_system;
use crate::format::vindex3::fixtures::dense_f32_model;
use crate::format::vindex3::inspect::inspect_container;
use crate::format::vindex3::opplan::exec::tests::gemma4::{closure, encoded, miniature_gemma4};
use crate::format::vindex3::opplan::{
    plan_component_ops, AttentionResidualExitOp, AttentionResidualLayerOp, AttnResSiteOp,
    ComponentOpPlan, HybridFfnOp, LayerFfn, NormOp, OperandRef, QkNormOp, RoutedFfnOp,
    SharedExpertOp,
};

/// The layer every per-layer mutation lands on; not 0, so a refusal that
/// always names the first layer is caught.
const L: usize = 1;
const OTHER_EPS: f64 = 1e-2;
const OTHER_OFFSET: f32 = 0.5;

fn dense() -> ComponentOpPlan {
    let source = tempfile::tempdir().unwrap();
    dense_f32_model(source.path());
    let inventory = larql_models::inventory::build_inventory(source.path()).unwrap();
    let container = tempfile::tempdir().unwrap();
    encode_system(&[("target".to_string(), inventory)], container.path()).unwrap();
    let inspection = inspect_container(container.path(), false).unwrap();
    plan_component_ops(&inspection, container.path(), "target")
        .unwrap()
        .plan
        .unwrap()
}

fn hybrid() -> ComponentOpPlan {
    let dir = tempfile::tempdir().unwrap();
    miniature_gemma4(dir.path(), None);
    closure(encoded(dir.path()).path()).plan.unwrap()
}

/// The hybrid fixture with each routed half alone, under the rule the
/// descriptor path runs on its own.
fn routed() -> ComponentOpPlan {
    let mut plan = hybrid();
    for layer in &mut plan.layers {
        let Some(LayerFfn::Hybrid(op)) = &layer.ffn else {
            panic!("the fixture is hybrid throughout");
        };
        let mut op = op.routed.clone();
        op.router_kind = MoeRouterKind::TopKThenSoftmax;
        op.routing_policy = ExpertRoutingPolicy::NormalisedOverSelected;
        layer.ffn = Some(LayerFfn::Routed(Box::new(op)));
        layer.post_ffn_norm = None;
    }
    plan
}

fn hybrid_op(plan: &mut ComponentOpPlan) -> &mut HybridFfnOp {
    match &mut plan.layers[L].ffn {
        Some(LayerFfn::Hybrid(op)) => op,
        other => panic!("not hybrid: {other:?}"),
    }
}

fn routed_op(plan: &mut ComponentOpPlan) -> &mut RoutedFfnOp {
    match &mut plan.layers[L].ffn {
        Some(LayerFfn::Routed(op)) => op,
        other => panic!("not routed: {other:?}"),
    }
}

fn pre_attention(plan: &mut ComponentOpPlan) -> &mut NormOp {
    plan.layers[L].pre_attention_norm.as_mut().unwrap()
}

fn any_operand(plan: &ComponentOpPlan) -> OperandRef {
    plan.layers[L].attention.softmax().unwrap().q.clone()
}

type Mutate = fn(&mut ComponentOpPlan);

/// Each mutation must be refused with `needle`, and with the layer when
/// `in_layer`.
fn assert_refused(plan: &ComponentOpPlan, in_layer: bool, cases: &[(&str, Mutate)]) {
    refuse_unlowered_fields(plan).expect("the unmutated plan is lowered");
    for (needle, mutate) in cases {
        let mut mutated = plan.clone();
        mutate(&mut mutated);
        let why = refuse_unlowered_fields(&mutated)
            .expect_err(needle)
            .to_string();
        assert!(why.contains(needle), "`{why}` lacks `{needle}`");
        assert!(!in_layer || why.contains("layer 1"), "{why}");
        assert!(why.contains("`production` backend"), "{why}");
    }
}

#[test]
fn whole_plan_facts_are_refused() {
    let site = "residual topology";
    assert_refused(
        &dense(),
        false,
        &[
            (site, |p| {
                p.residual_topology = ResidualTopology::AttentionResidual { block_size: 1 }
            }),
            (site, |p| {
                let operand = any_operand(p);
                p.attention_residual_exit = Some(AttentionResidualExitOp {
                    norm: operand.clone(),
                    proj: operand,
                })
            }),
            ("the embedding norm declares a LayerNorm", |p| {
                p.embedding.as_mut().unwrap().norm = Some(EmbeddingNorm {
                    kind: NormType::LayerNorm,
                    eps: OTHER_EPS,
                })
            }),
            ("the final norm declares a LayerNorm", |p| {
                p.final_norm.as_mut().unwrap().kind = NormType::LayerNorm
            }),
        ],
    );
}

#[test]
fn layer_and_attention_facts_are_refused() {
    assert_refused(
        &dense(),
        true,
        &[
            ("pre-attention norm declares a LayerNorm", |p| {
                pre_attention(p).kind = NormType::LayerNorm
            }),
            ("pre-attention norm declares a norm bias", |p| {
                let operand = any_operand(p);
                pre_attention(p).bias = Some(operand)
            }),
            ("pre-attention norm declares an epsilon", |p| {
                pre_attention(p).eps = OTHER_EPS
            }),
            ("pre-FFN norm declares a LayerNorm", |p| {
                p.layers[L].pre_ffn_norm.as_mut().unwrap().kind = NormType::LayerNorm
            }),
            ("post-attention norm declares a LayerNorm", |p| {
                let mut norm = pre_attention(p).clone();
                norm.kind = NormType::LayerNorm;
                p.layers[L].post_attention_norm = Some(norm)
            }),
            ("post-FFN norm declares a LayerNorm", |p| {
                let mut norm = pre_attention(p).clone();
                norm.kind = NormType::LayerNorm;
                p.layers[L].post_ffn_norm = Some(norm)
            }),
            ("relative position", |p| {
                p.layers[L].attention.softmax_mut().unwrap().position = PositionPolicy::Relative {
                    d_rel: 4,
                    extent: 8,
                }
            }),
            ("Q/K norm over the full projection", |p| {
                let operand = any_operand(p);
                p.layers[L].attention.softmax_mut().unwrap().qk_norm = Some(QkNormOp {
                    scope: QkNormScope::FullProjection,
                    weight_offset: 0.0,
                    q: operand.clone(),
                    k: operand,
                })
            }),
            ("a residual site other than plain addition", |p| {
                let operand = any_operand(p);
                let site = AttnResSiteOp {
                    norm: operand.clone(),
                    proj: operand,
                };
                p.layers[L].attention_residual = Some(AttentionResidualLayerOp {
                    attention: site.clone(),
                    ffn: site,
                })
            }),
        ],
    );
}

#[test]
fn routed_facts_are_refused() {
    assert_refused(
        &routed(),
        true,
        &[
            ("routed branch scale of 2.5", |p| {
                routed_op(p).branch_scale = Some(2.5)
            }),
            ("shared expert", |p| {
                let operand = any_operand(p);
                let op = routed_op(p);
                op.shared = Some(SharedExpertOp {
                    intermediate_size: op.expert_intermediate_size,
                    activation: op.activation,
                    gate_policy: op.gate_policy,
                    gate: operand.clone(),
                    up: operand.clone(),
                    down: operand,
                    branch_gate: None,
                })
            }),
            ("TopKThenSoftmax router whose weights are", |p| {
                routed_op(p).routing_policy = ExpertRoutingPolicy::SoftmaxThenSelect
            }),
            ("TopKSoftmax router whose weights are", |p| {
                routed_op(p).router_kind = MoeRouterKind::TopKSoftmax
            }),
            ("post-FFN norm on a routed FFN", |p| {
                let norm = p.layers[L].pre_ffn_norm.clone();
                p.layers[L].post_ffn_norm = norm
            }),
            ("pre-FFN norm weight offset of 0.5", |p| {
                p.layers[L].pre_ffn_norm.as_mut().unwrap().weight_offset = OTHER_OFFSET
            }),
        ],
    );
}

#[test]
fn hybrid_facts_are_refused() {
    assert_refused(
        &hybrid(),
        true,
        &[
            ("routed branch scale of 2.5", |p| {
                hybrid_op(p).routed.branch_scale = Some(2.5)
            }),
            ("router bias", |p| {
                let operand = any_operand(p);
                hybrid_op(p).routed.router_bias = Some(operand)
            }),
            ("pre-experts norm declares a LayerNorm", |p| {
                hybrid_op(p).pre_experts_norm.kind = NormType::LayerNorm
            }),
            ("post-dense norm declares a norm bias", |p| {
                let operand = any_operand(p);
                hybrid_op(p).post_dense_norm.bias = Some(operand)
            }),
            ("post-dense norm declares an epsilon", |p| {
                hybrid_op(p).post_dense_norm.eps = OTHER_EPS
            }),
            ("post-experts norm declares a weight offset", |p| {
                hybrid_op(p).post_experts_norm.weight_offset = OTHER_OFFSET
            }),
            ("router norm declares an epsilon", |p| {
                hybrid_op(p).routed.router_norm_eps = Some(OTHER_EPS)
            }),
        ],
    );
}
