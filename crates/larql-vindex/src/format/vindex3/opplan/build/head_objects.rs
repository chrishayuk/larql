//! Closure of the head-side objects beside the token table and the head:
//! the learned input position table, the embedding norm's operands and the
//! final norm's bias, plus the attention bias declarations' contradictions.

use std::collections::BTreeMap;

use super::super::super::encode::segment::SegmentTensor;
use super::super::super::graph::surface::{AttentionSurface, ExecutionSurface};
use super::super::super::graph::{LogicalObject, ObjectKind};
use super::super::ClosureDefect;
use larql_models::config::InputPositionEncoding;

/// Declaring two attention-bias forms at once is a contradiction, refused
/// rather than resolved in favour of either.
pub(super) fn bias_contradictions(
    attn: Option<&AttentionSurface>,
    component: &str,
    defects: &mut Vec<ClosureDefect>,
) {
    if attn.is_some_and(|a| {
        a.output_bias == Some(true) && (a.attention_bias == Some(true) || a.qkv_bias == Some(true))
    }) {
        defects.push(ClosureDefect::ContradictoryDeclaration {
            component: component.to_string(),
            detail: "`output_bias` (output projection alone biased) is declared beside \
                     `attention_bias` or `qkv_bias`, which bias Q/K/V"
                .to_string(),
        });
    }
    if attn.is_some_and(|a| a.attention_bias == Some(true) && a.qkv_bias == Some(true)) {
        defects.push(ClosureDefect::ContradictoryDeclaration {
            component: component.to_string(),
            detail: "`attention_bias` (Q/K/V and output biased) and `qkv_bias` (Q/K/V only, \
                     output unbiased) are both declared true"
                .to_string(),
        });
    }
}

/// The operands of what runs between the token lookup and layer 0.
pub(super) struct InputOperands {
    pub position: Option<(InputPositionEncoding, String, SegmentTensor)>,
    /// The embedding norm's object, weight and bias.
    pub norm: Option<(String, SegmentTensor, SegmentTensor)>,
}

pub(super) fn input_operands(
    surface: &ExecutionSurface,
    tables: &BTreeMap<ObjectKind, (&LogicalObject, Vec<SegmentTensor>)>,
    component: &str,
    hidden: usize,
    defects: &mut Vec<ClosureDefect>,
) -> InputOperands {
    let head = surface.head.as_ref();
    let position = head.and_then(|h| h.input_position);
    let affine = head
        .and_then(|h| h.embedding_norm)
        .is_some_and(|n| n.affine);
    InputOperands {
        position: position_table(position, tables, component, hidden, defects),
        norm: embedding_norm(affine, tables, component, hidden, defects),
    }
}

/// The embedding norm's weight and bias: present iff the head surface
/// declares an affine one.
fn embedding_norm(
    affine: bool,
    tables: &BTreeMap<ObjectKind, (&LogicalObject, Vec<SegmentTensor>)>,
    component: &str,
    hidden: usize,
    defects: &mut Vec<ClosureDefect>,
) -> Option<(String, SegmentTensor, SegmentTensor)> {
    let kind = ObjectKind::EmbeddingNorm;
    let detail = match (affine, tables.contains_key(&kind)) {
        (true, true) => return weight_and_bias(kind, tables, hidden, defects),
        (false, false) => return None,
        (true, false) => {
            "the head surface declares an embedding norm with a weight and a bias, and the \
             component owns no embedding-norm object"
        }
        (false, true) => {
            "an embedding-norm object is present and the head surface declares no embedding \
             norm with operands — they would be read by nothing"
        }
    };
    defects.push(ClosureDefect::ObjectShape {
        object: format!("{component}.{}", kind.name()),
        detail: detail.to_string(),
    });
    None
}

/// The learned input position table: present iff the head surface
/// declares one, as exactly one `[table_rows, hidden]` tensor.
fn position_table(
    input_position: Option<InputPositionEncoding>,
    tables: &BTreeMap<ObjectKind, (&LogicalObject, Vec<SegmentTensor>)>,
    component: &str,
    hidden: usize,
    defects: &mut Vec<ClosureDefect>,
) -> Option<(InputPositionEncoding, String, SegmentTensor)> {
    let object_id = || format!("{component}.{}", ObjectKind::PositionEmbedding.name());
    match (input_position, tables.get(&ObjectKind::PositionEmbedding)) {
        (Some(encoding), Some((object, tensors))) => {
            let [tensor] = tensors.as_slice() else {
                defects.push(ClosureDefect::ObjectShape {
                    object: object.id.clone(),
                    detail: format!("expected exactly 1 tensor, found {}", tensors.len()),
                });
                return None;
            };
            let expected = vec![encoding.table_rows(), hidden];
            if tensor.shape != expected {
                defects.push(ClosureDefect::GeometryMismatch {
                    tensor: format!("{}/{}", object.id, tensor.name),
                    expected,
                    actual: tensor.shape.clone(),
                });
            }
            Some((encoding, object.id.clone(), tensor.clone()))
        }
        (Some(_), None) => {
            defects.push(ClosureDefect::ObjectShape {
                object: object_id(),
                detail: "the head surface declares a learned input position table, and the \
                         component owns no position-embedding object"
                    .to_string(),
            });
            None
        }
        (None, Some(_)) => {
            defects.push(ClosureDefect::ObjectShape {
                object: object_id(),
                detail: "a position-embedding object is present and the head surface declares \
                         no input position encoding — the table would be read by nothing"
                    .to_string(),
            });
            None
        }
        (None, None) => None,
    }
}

/// The final norm's weight and bias, under a surface that declares norm
/// biases.
pub(super) fn final_norm_with_bias(
    tables: &BTreeMap<ObjectKind, (&LogicalObject, Vec<SegmentTensor>)>,
    hidden: usize,
    defects: &mut Vec<ClosureDefect>,
) -> Option<(String, SegmentTensor, Option<SegmentTensor>)> {
    let (object, weight, bias) = weight_and_bias(ObjectKind::FinalNorm, tables, hidden, defects)?;
    Some((object, weight, Some(bias)))
}

/// A norm object of exactly two `[hidden]` tensors, one per leaf.
fn weight_and_bias(
    kind: ObjectKind,
    tables: &BTreeMap<ObjectKind, (&LogicalObject, Vec<SegmentTensor>)>,
    hidden: usize,
    defects: &mut Vec<ClosureDefect>,
) -> Option<(String, SegmentTensor, SegmentTensor)> {
    let (object, tensors) = tables.get(&kind)?;
    let leaf = |t: &&SegmentTensor, name: &str| t.name.rsplit('.').next() == Some(name);
    let weight = tensors.iter().find(|t| leaf(t, "weight"));
    let bias = tensors.iter().find(|t| leaf(t, "bias"));
    let (Some(weight), Some(bias), 2) = (weight, bias, tensors.len()) else {
        defects.push(ClosureDefect::ObjectShape {
            object: object.id.clone(),
            detail: format!(
                "norm biases are declared: expected one `weight` and one `bias` tensor, found {:?}",
                tensors.iter().map(|t| t.name.as_str()).collect::<Vec<_>>()
            ),
        });
        return None;
    };
    for tensor in [weight, bias] {
        if tensor.shape != [hidden] {
            defects.push(ClosureDefect::GeometryMismatch {
                tensor: format!("{}/{}", object.id, tensor.name),
                expected: vec![hidden],
                actual: tensor.shape.clone(),
            });
        }
    }
    Some((object.id.clone(), weight.clone(), bias.clone()))
}
