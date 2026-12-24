//! Which object a tensor belongs to when two artifacts spell it alike.

use crate::format::vindex3::graph::{
    most_specific_owner, LogicalObject, ObjectKind, SourceBinding,
};

fn object(id: &str, artifact: &str, prefix: &str) -> LogicalObject {
    LogicalObject {
        retained: Vec::new(),
        id: id.to_string(),
        component: id.to_string(),
        kind: ObjectKind::DecoderStack,
        source_bindings: vec![SourceBinding {
            artifact: artifact.to_string(),
            tensor_prefix: prefix.to_string(),
            tensors: 1,
            bytes: 1,
        }],
        representations: Vec::new(),
    }
}

#[test]
fn a_deeper_binding_into_another_artifact_does_not_take_a_tensor() {
    let objects = [
        object("target.stack", "target", "model.layers"),
        object("draft.block", "draft", "model.layers.0"),
    ];
    let owner = |artifact: &str, name: &str| {
        most_specific_owner(&objects, artifact, name).map(|o| o.id.as_str())
    };
    let name = "model.layers.0.weight";
    assert_eq!(owner("target", name), Some("target.stack"));
    assert_eq!(owner("draft", name), Some("draft.block"));
    assert_eq!(owner("draft", "model.layers.1.weight"), None);
    assert_eq!(owner("elsewhere", name), None);
}
