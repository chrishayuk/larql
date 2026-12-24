//! Gemma 4 E2B/E4B's per-layer input stream through the plan gate: its
//! tensors are owned when the model declares it, and refused when it does not.

use crate::format::vindex3::graph::{GraphFeature, ObjectKind, GRAPH_SCHEMA_FEATURES};
use crate::format::vindex3::plan::capability::Capability;
use crate::format::vindex3::plan::tests_support::{
    gemma4_shaped_target_with, GEMMA4_FIXTURE_LAYERS, GEMMA4_HIDDEN, GEMMA4_VOCAB,
};
use crate::format::vindex3::plan::{plan_system, SystemPlan};
use larql_models::config::Activation;

const WIDTH: usize = 16;
const IMAGE_POSITIONS: &str = "vision_config.per_layer_input_positions";
const GROUPS: [(&str, ObjectKind); 3] = [
    ("embed_tokens_per_layer", ObjectKind::LayerInputTable),
    (
        "per_layer_model_projection",
        ObjectKind::LayerInputProjection,
    ),
    ("per_layer_projection_norm", ObjectKind::LayerInputNorm),
];

/// The checkpoint with the stream's tensors, declaring `width`.
fn plan(width: usize) -> SystemPlan {
    let dir = tempfile::tempdir().unwrap();
    let all = GEMMA4_FIXTURE_LAYERS * WIDTH;
    let shapes = [
        vec![GEMMA4_VOCAB, all],
        vec![all, GEMMA4_HIDDEN],
        vec![WIDTH],
    ];
    let inventory = gemma4_shaped_target_with(
        dir.path(),
        |config| config["text_config"]["hidden_size_per_layer_input"] = serde_json::json!(width),
        |tensors| {
            for ((name, _), shape) in GROUPS.iter().zip(shapes) {
                tensors.push((format!("model.language_model.{name}.weight"), shape));
            }
        },
    );
    plan_system(&[("gemma4-artifact".to_string(), inventory)])
}

fn blockers(plan: &SystemPlan) -> Vec<String> {
    let findings = plan.artifacts.iter().flat_map(|a| &a.findings);
    findings
        .filter(|f| f.blocks())
        .map(|f| f.subject.clone())
        .collect()
}

#[test]
fn a_declared_streams_tensors_are_objects_of_their_own() {
    let plan = plan(WIDTH);
    for (name, kind) in GROUPS {
        let object = plan.graph.objects.iter().find(|o| o.kind == kind);
        let bindings = &object
            .unwrap_or_else(|| panic!("{name} is unowned"))
            .source_bindings;
        assert_eq!(bindings.len(), 1);
        assert!(bindings[0].tensor_prefix.ends_with(name));
    }
    // Neither neighbour, whose name fragments two of them contain, took one.
    for kind in [ObjectKind::Embedding, ObjectKind::FinalNorm] {
        let object = plan.graph.objects.iter().find(|o| o.kind == kind).unwrap();
        let bound: usize = object.source_bindings.iter().map(|b| b.tensors).sum();
        assert_eq!(bound, 1, "{}", object.id);
    }
}

#[test]
fn the_graph_states_the_arithmetic_and_asks_for_a_reader_that_knows_it() {
    let graph = plan(WIDTH).graph;
    assert_eq!(graph.schema, GRAPH_SCHEMA_FEATURES);
    assert_eq!(graph.required_features, [GraphFeature::LayerInputStream]);
    let target = graph.primary_text_component().unwrap();
    let stream = target.layer_input_stream.unwrap();
    assert_eq!(stream.width, WIDTH);
    assert_eq!(stream.lookup_scale, 4.0);
    assert_eq!(stream.projection_scale, 0.125);
    assert!((stream.combine_scale.powi(2) - 0.5).abs() < f64::EPSILON);
    assert_eq!(stream.activation, Activation::GeluTanh);
}

/// Text runs. Image input does not: its positions have no token id.
#[test]
fn a_declared_stream_admits_text_and_blocks_what_has_no_token_id() {
    let plan = plan(WIDTH);
    assert_eq!(blockers(&plan), [IMAGE_POSITIONS]);
    let admits = |capability: Capability| {
        let status = plan
            .capabilities
            .iter()
            .find(|c| c.capability == capability);
        status.unwrap().admissible
    };
    assert!(admits(Capability::TextGeneration));
    assert!(!admits(Capability::ImageConditioned));
}

/// Tensors without the declaration get no owner, and no neighbour's.
#[test]
fn an_undeclared_streams_tensors_are_refused_by_name() {
    let plan = plan(0);
    assert!(!plan.admissible);
    let blocked = blockers(&plan);
    for (name, kind) in GROUPS {
        assert!(blocked.iter().any(|s| s.ends_with(name)), "{blocked:?}");
        assert!(plan.graph.objects.iter().all(|o| o.kind != kind));
    }
}
