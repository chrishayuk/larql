//! The per-layer input stream: represented, and not yet run.

use super::super::super::graph::Component;
use super::super::ClosureDefect;

/// The refusal of a component that declares a stream. Its tensors are owned
/// and its arithmetic is stated; no executor computes it, and a stack run
/// without it answers fluently as a different model.
pub(super) fn unimplemented_stream(component: &Component) -> Option<ClosureDefect> {
    let stream = component.layer_input_stream?;
    Some(ClosureDefect::UnimplementedSemantic {
        component: component.id.clone(),
        fact: format!(
            "a per-token input stream of width {} read by every layer",
            stream.width
        ),
        representable_as: "Component.layer_input_stream".to_string(),
    })
}
