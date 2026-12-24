//! A stream no executor computes is refused, never skipped.

use super::super::layer_inputs::unimplemented_stream;
use super::*;
use crate::format::vindex3::graph::{Component, ComponentRole};
use larql_models::config::{Activation, LayerInputStream};

fn component(layer_input_stream: Option<LayerInputStream>) -> Component {
    Component {
        id: "target".into(),
        role: ComponentRole::PrimaryText,
        source_artifact: "gemma4".into(),
        num_layers: 1,
        hidden_size: 8,
        attention: None,
        execution: None,
        perception: None,
        layer_input_stream,
    }
}

#[test]
fn a_component_with_a_stream_is_refused_by_name() {
    let stream = LayerInputStream {
        width: 4,
        lookup_scale: 2.0,
        projection_scale: 0.5,
        norm_eps: 1e-6,
        combine_scale: 0.5,
        activation: Activation::GeluTanh,
    };
    let Some(ClosureDefect::UnimplementedSemantic { fact, .. }) =
        unimplemented_stream(&component(Some(stream)))
    else {
        panic!("the stream was accepted");
    };
    assert!(fact.contains("width 4"), "{fact}");
    assert!(unimplemented_stream(&component(None)).is_none());
}
