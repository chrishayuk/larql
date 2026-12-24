//! Every fact the interpreters execute and this lowering has no slot for is
//! refused by name. One mutation per fact, over plans that pass unmutated,
//! so each refusal is about that fact alone. None of this needs a device.

use larql_models::config::{
    Activation, EmbeddingNorm, LayerInputStream, NormType, PositionPolicy, QkNormScope,
    ResidualTopology, RotaryFrequencyBasis, SublayerOrder,
};
use larql_models::{ExpertRoutingPolicy, MoeRouterKind};

use super::super::plan_fields::refuse_unlowered_fields;
use crate::format::vindex3::encode::encode_system;
use crate::format::vindex3::fixtures::dense_f32_model;
use crate::format::vindex3::inspect::inspect_container;
use crate::format::vindex3::opplan::exec::tests::gemma4::{closure, encoded, miniature_gemma4};
use crate::format::vindex3::opplan::{
    plan_component_ops, AffineOperands, AttentionResidualExitOp, AttentionResidualLayerOp,
    AttnResSiteOp, CarrierNormsOp, ComponentOpPlan, HybridFfnOp, LayerFfn, LayerInputStreamOp,
    NormOp, OperandRef, QkNormOp, RoutedFfnOp, SharedExpertOp,
};

/// The layer every per-layer mutation lands on; not 0, so a refusal that
/// always names the first layer is caught.
const L: usize = 1;
const PARALLEL: &str =
    "a routed or hybrid FFN in a block that runs attention and the FFN in parallel";
const CARRIER: &str =
    "a routed or hybrid FFN in a block that normalises the residual stream itself";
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

fn pre_ffn(plan: &mut ComponentOpPlan) -> &mut NormOp {
    plan.layers[L].pre_ffn_norm.as_mut().unwrap()
}

fn carrier_norms(plan: &ComponentOpPlan) -> Option<CarrierNormsOp> {
    let norm = plan.layers[L].pre_ffn_norm.clone().unwrap();
    Some(CarrierNormsOp {
        attention: norm.clone(),
        ffn: norm,
    })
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
            ("a per-token input stream", |p| {
                let operand = any_operand(p);
                p.layer_inputs = Some(LayerInputStreamOp {
                    stream: LayerInputStream {
                        width: 1,
                        lookup_scale: 1.0,
                        projection_scale: 1.0,
                        norm_eps: OTHER_EPS,
                        combine_scale: 1.0,
                        activation: Activation::Silu,
                    },
                    table: operand.clone(),
                    projection: operand,
                    norm: pre_ffn(p).clone(),
                })
            }),
            ("a bias on the logits", |p| {
                let operand = any_operand(p);
                p.output.as_mut().unwrap().bias = Some(operand);
            }),
            ("the embedding norm declares a LayerNorm", |p| {
                p.embedding.as_mut().unwrap().norm = Some(EmbeddingNorm {
                    kind: NormType::LayerNorm,
                    eps: OTHER_EPS,
                    affine: false,
                })
            }),
            ("a learned weight and bias", |p| {
                let operand = any_operand(p);
                let embedding = p.embedding.as_mut().unwrap();
                embedding.norm = Some(EmbeddingNorm {
                    kind: NormType::RmsNorm,
                    eps: OTHER_EPS,
                    affine: true,
                });
                embedding.norm_operands = Some(AffineOperands {
                    weight: operand.clone(),
                    bias: operand,
                });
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
            ("an up-projection bias on a gated FFN", |p| {
                let operand = any_operand(p);
                match &mut p.layers[L].ffn {
                    Some(LayerFfn::Dense(op)) => op.up_bias = Some(operand),
                    other => panic!("not dense: {other:?}"),
                }
            }),
            (
                "a norm on a branch output beside one on the residual stream",
                |p| {
                    p.layers[L].carrier_norms = carrier_norms(p);
                    p.layers[L].post_ffn_norm = p.layers[L].pre_ffn_norm.clone();
                },
            ),
            ("an interleaved rotary: adjacent pairs over 4", |p| {
                p.layers[L].attention.softmax_mut().unwrap().position =
                    PositionPolicy::InterleavedRope {
                        theta: 10_000.0,
                        rotary_dim: 4,
                    };
            }),
            ("ALiBi: a per-head distance bias", |p| {
                p.layers[L].attention.softmax_mut().unwrap().position = PositionPolicy::Alibi;
            }),
            ("a rotary block of width 1, which rotates nothing", |p| {
                let op = p.layers[L].attention.softmax_mut().unwrap();
                op.position = PositionPolicy::PartialRope {
                    theta: 10_000.0,
                    rotary_fraction: 1.0 / op.head_dim as f64,
                    basis: RotaryFrequencyBasis::RotaryWidth,
                }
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
            (PARALLEL, |p| {
                p.layers[L].sublayer_order = SublayerOrder::Parallel
            }),
            (CARRIER, |p| p.layers[L].carrier_norms = carrier_norms(p)),
            ("post-FFN norm on a routed FFN", |p| {
                let norm = p.layers[L].pre_ffn_norm.clone();
                p.layers[L].post_ffn_norm = norm
            }),
            ("pre-FFN norm declares a LayerNorm", |p| {
                pre_ffn(p).kind = NormType::LayerNorm
            }),
            ("pre-FFN norm declares a norm bias", |p| {
                let operand = any_operand(p);
                pre_ffn(p).bias = Some(operand)
            }),
            ("pre-FFN norm weight offset of 0.5", |p| {
                pre_ffn(p).weight_offset = OTHER_OFFSET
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
            ("pre-FFN norm declares a LayerNorm", |p| {
                pre_ffn(p).kind = NormType::LayerNorm
            }),
            (PARALLEL, |p| {
                p.layers[L].sublayer_order = SublayerOrder::Parallel
            }),
            (CARRIER, |p| p.layers[L].carrier_norms = carrier_norms(p)),
            ("projection biases on a hybrid FFN's dense half", |p| {
                let operand = any_operand(p);
                hybrid_op(p).dense.down_bias = Some(operand)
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
