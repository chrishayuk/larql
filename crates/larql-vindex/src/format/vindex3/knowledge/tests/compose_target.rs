//! Gates for #907: a compose edit is refused on every FFN layout a feature
//! slot edit cannot change exactly — an FFN with an up or down bias, an
//! ungated FFN, a routed layer — at each path that would install one.

use crate::format::vindex3::fixtures::{encode_fixture_container, miniature_glimmer, G_HIDDEN};
use crate::format::vindex3::fixtures_gpt2::miniature_gpt2;
use crate::format::vindex3::fixtures_gpt_neo::miniature_gpt_neo;
use crate::format::vindex3::fixtures_routed::miniature_routed;
use crate::format::vindex3::inspect::inspect_container;
use crate::format::vindex3::opplan::{plan_component_ops, ComponentOpPlan, FfnOp, LayerFfn};
use crate::patch::format::{encode_gate_vector, PatchOp, VindexPatch};

use super::super::compose_target::{check_patch_compose_targets, compose_ffn};
use super::super::KnowledgeOverlay;

fn plan_for(write: impl FnOnce(&std::path::Path), name: &str) -> ComponentOpPlan {
    let checkpoint = tempfile::tempdir().unwrap();
    let container = tempfile::tempdir().unwrap();
    encode_fixture_container(write, checkpoint.path(), container.path(), name);
    let inspection = inspect_container(container.path(), false).unwrap();
    plan_component_ops(&inspection, container.path(), "target")
        .unwrap()
        .plan
        .unwrap()
}

fn dense_mut(plan: &mut ComponentOpPlan, layer: usize) -> &mut FfnOp {
    match plan.layers[layer].ffn.as_mut() {
        Some(LayerFfn::Dense(ffn)) => ffn,
        _ => panic!("layer {layer} of the fixture is dense"),
    }
}

/// A glimmer plan with one fact about layer 0's FFN changed.
fn glimmer_with(edit: impl FnOnce(&mut FfnOp)) -> ComponentOpPlan {
    let mut plan = plan_for(miniature_glimmer, "compose-target");
    edit(dense_mut(&mut plan, 0));
    plan
}

fn refusal(plan: &ComponentOpPlan, layer: usize) -> String {
    compose_ffn(plan, layer).unwrap_err().to_string()
}

fn vector_op(layer: usize, update: bool) -> PatchOp {
    let v = Some(encode_gate_vector(&[1.0; G_HIDDEN]));
    if update {
        PatchOp::Update {
            layer,
            feature: 0,
            gate_vector_b64: None,
            up_vector_b64: None,
            down_vector_b64: v,
            down_meta: None,
        }
    } else {
        PatchOp::Insert {
            layer,
            feature: 0,
            relation: None,
            entity: "e".into(),
            target: "t".into(),
            confidence: None,
            gate_vector_b64: v.clone(),
            up_vector_b64: v.clone(),
            down_vector_b64: v,
            down_meta: None,
        }
    }
}

fn patch_of(operations: Vec<PatchOp>) -> VindexPatch {
    VindexPatch {
        version: 1,
        base_model: "compose-target".into(),
        base_checksum: None,
        created_at: String::new(),
        description: None,
        author: None,
        tags: vec![],
        operations,
    }
}

#[test]
fn a_gated_bias_free_ffn_is_addressed_by_its_own_operands() {
    let plan = plan_for(miniature_glimmer, "compose-target");
    let Some(LayerFfn::Dense(ffn)) = &plan.layers[0].ffn else {
        panic!("dense");
    };
    let target = compose_ffn(&plan, 0).unwrap();
    assert_eq!(Some(target.gate), ffn.gate.as_ref());
    assert_eq!(target.up, &ffn.up);
    assert_eq!(target.down, &ffn.down);
}

#[test]
fn each_declared_ffn_bias_is_refused_by_name() {
    let up = glimmer_with(|ffn| ffn.up_bias = Some(ffn.down.clone()));
    let message = refusal(&up, 0);
    assert!(
        message.contains("INSERT cannot yet edit an FFN with biases")
            && message.contains("declares up_bias,")
            && message.contains("#907"),
        "{message}"
    );

    let down = glimmer_with(|ffn| ffn.down_bias = Some(ffn.down.clone()));
    assert!(refusal(&down, 0).contains("declares down_bias,"));

    let both = glimmer_with(|ffn| {
        ffn.up_bias = Some(ffn.down.clone());
        ffn.down_bias = Some(ffn.down.clone());
    });
    assert!(refusal(&both, 0).contains("declares up_bias and down_bias"));
    // Only the layer that declares the bias is refused.
    assert!(compose_ffn(&both, 1).is_ok());
}

/// Before #907 an ungated layer received the gate row AND the up row on
/// the one `up` operand, and the later edit overwrote the earlier.
#[test]
fn an_ungated_ffn_is_refused() {
    let plan = glimmer_with(|ffn| ffn.gate = None);
    let message = refusal(&plan, 0);
    assert!(
        message.contains("INSERT cannot yet edit an ungated FFN") && message.contains("#907"),
        "{message}"
    );
}

#[test]
fn gpt2_and_gpt_neo_plans_are_refused_for_their_biases() {
    for plan in [
        plan_for(|d| drop(miniature_gpt2(d)), "compose-gpt2"),
        plan_for(|d| drop(miniature_gpt_neo(d)), "compose-gpt-neo"),
    ] {
        for layer in 0..plan.layers.len() {
            let message = refusal(&plan, layer);
            assert!(
                message.contains("declares up_bias and down_bias"),
                "{message}"
            );
        }
    }
}

#[test]
fn routed_and_out_of_range_layers_are_refused() {
    let routed = plan_for(miniature_routed, "compose-routed");
    let layer = routed
        .layers
        .iter()
        .position(|l| !matches!(l.ffn, Some(LayerFfn::Dense(_))))
        .expect("the routed miniature has a routed layer");
    assert!(refusal(&routed, layer).contains("is routed"));
    assert!(refusal(&routed, routed.layers.len()).contains("beyond the plan"));
}

/// The execution seam fails closed: compose state on a biased layer derives
/// no operand edits, so an overlay that got there cannot run.
#[test]
fn operand_overrides_refuse_a_biased_or_ungated_layer() {
    for plan in [
        glimmer_with(|ffn| ffn.up_bias = Some(ffn.down.clone())),
        glimmer_with(|ffn| ffn.gate = None),
    ] {
        let mut overlay = KnowledgeOverlay::new();
        overlay.set_down_vector(0, 0, vec![1.0; G_HIDDEN]);
        let message = overlay.operand_overrides(&plan).unwrap_err().to_string();
        assert!(message.contains("#907"), "{message}");
    }
}

#[test]
fn a_patch_installing_vectors_on_a_refused_layer_is_refused_whole() {
    let plan = glimmer_with(|ffn| ffn.up_bias = Some(ffn.down.clone()));
    for update in [false, true] {
        // An admissible op first: the refusal still names the bad one.
        let patch = patch_of(vec![vector_op(1, update), vector_op(0, update)]);
        let message = check_patch_compose_targets(&patch, &plan)
            .unwrap_err()
            .to_string();
        assert!(
            message.contains("patch op 1:") && message.contains("FFN with biases"),
            "{message}"
        );
    }
}

#[test]
fn a_patch_that_changes_no_ffn_weight_passes() {
    let plan = glimmer_with(|ffn| ffn.up_bias = Some(ffn.down.clone()));
    let patch = patch_of(vec![
        PatchOp::Delete {
            layer: 0,
            feature: 0,
            reason: None,
        },
        PatchOp::Update {
            layer: 0,
            feature: 0,
            gate_vector_b64: None,
            up_vector_b64: None,
            down_vector_b64: None,
            down_meta: None,
        },
        vector_op(1, false),
    ]);
    check_patch_compose_targets(&patch, &plan).unwrap();
}
