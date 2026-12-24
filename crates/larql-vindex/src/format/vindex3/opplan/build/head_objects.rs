//! Closure of the head-side objects beside the token table and the head:
//! the learned input position table, the embedding norm's operands and the
//! final norm's bias, plus the attention bias declarations' contradictions.

use std::collections::BTreeMap;

use super::super::super::encode::segment::SegmentTensor;
use super::super::super::graph::surface::{AttentionSurface, ExecutionSurface, HeadSurface};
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
    pub projections: Option<WidthProjections>,
}

/// One operand per side of the stack, by object id.
pub(super) struct WidthProjections {
    pub input: (String, SegmentTensor),
    pub output: (String, SegmentTensor),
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
    let width = head.and_then(|h| h.projected_width);
    InputOperands {
        projections: width_projections(width, surface, tables, component, hidden, defects),
        position: position_table(position, tables, component, hidden, defects),
        norm: embedding_norm(affine, tables, component, hidden, defects),
    }
}

/// The projections between the token width and the stack's: both present
/// iff the head surface declares a width of its own, each exactly one
/// tensor. OPT is the one reference, and it neither scales nor norms its
/// token rows, so a scale or a norm beside them has no known order.
fn width_projections(
    width: Option<usize>,
    surface: &ExecutionSurface,
    tables: &BTreeMap<ObjectKind, (&LogicalObject, Vec<SegmentTensor>)>,
    component: &str,
    hidden: usize,
    defects: &mut Vec<ClosureDefect>,
) -> Option<WidthProjections> {
    let scaled_or_normed = surface
        .head
        .as_ref()
        .is_some_and(|h| h.embed_scale.is_some() || h.embedding_norm.is_some());
    if width.is_some() && scaled_or_normed {
        defects.push(ClosureDefect::ContradictoryDeclaration {
            component: component.to_string(),
            detail: "a projected embedding width is declared beside an embedding scale or norm, \
                     and no reference orders them"
                .to_string(),
        });
    }
    let mut side = |kind: ObjectKind, shape: fn(usize, usize) -> [usize; 2]| {
        let detail = match (width, tables.get(&kind)) {
            (None, None) => return None,
            (Some(width), Some((object, tensors))) => {
                if let [tensor] = tensors.as_slice() {
                    hold_shape(object, tensor, &shape(width, hidden), defects);
                    return Some((object.id.clone(), tensor.clone()));
                }
                format!("expected exactly 1 tensor, found {}", tensors.len())
            }
            (Some(width), None) => format!(
                "the head surface declares a token width of {width} against a stack of {hidden}, \
                 and the component owns no {} object",
                kind.name()
            ),
            (None, Some(_)) => "the projection is present and the head surface declares no token \
                                width of its own — it would be read by nothing"
                .to_string(),
        };
        defects.push(ClosureDefect::ObjectShape {
            object: format!("{component}.{}", kind.name()),
            detail,
        });
        None
    };
    let input = side(ObjectKind::InputProjection, |width, hidden| [hidden, width]);
    let output = side(ObjectKind::OutputProjection, |width, hidden| {
        [width, hidden]
    });
    Some(WidthProjections {
        input: input?,
        output: output?,
    })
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

/// The output head's object, weight and declared bias.
///
/// A checkpoint that ships no `lm_head`-named group at all has no
/// `OutputHead` object: the tied-embeddings convention, not a missing
/// object. Reusing the embedding's own tensor is judged from
/// `head_reuses_embedding` alone (see
/// [`ModelArchitecture::output_head_reuses_embedding`](larql_models::config::ModelArchitecture::output_head_reuses_embedding)),
/// so the container never gets a second copy of the matrix. A checkpoint
/// that declares `tie_word_embeddings: false` and has no head tensor stays
/// `None`: a lost tensor, which must not become the embedding.
///
/// A bias is declared or it is not: a second tensor nothing declares, and a
/// declared one that is missing (a tied head included), are defects.
pub(super) fn output_head(
    head: Option<&HeadSurface>,
    tables: &BTreeMap<ObjectKind, (&LogicalObject, Vec<SegmentTensor>)>,
    component: &str,
    hidden: usize,
    embedding: Option<&(String, SegmentTensor)>,
    defects: &mut Vec<ClosureDefect>,
) -> Option<(String, SegmentTensor, Option<SegmentTensor>)> {
    let kind = ObjectKind::OutputHead;
    let vocab = head.map(|h| h.vocab_size);
    let biased = head.is_some_and(|h| h.bias);
    if biased
        && head
            .is_some_and(|h| h.output_multiplier.is_some() || h.final_logit_softcapping.is_some())
    {
        defects.push(ClosureDefect::ContradictoryDeclaration {
            component: component.to_string(),
            detail: "an output-head bias is declared beside an output multiplier or a logit \
                     softcap, and no reference orders the two"
                .to_string(),
        });
    }
    let Some((object, tensors)) = tables.get(&kind) else {
        if biased {
            defects.push(ClosureDefect::ObjectShape {
                object: format!("{component}.{}", kind.name()),
                detail: "the head surface declares an output-head bias, and the component owns no \
                         output-head object"
                    .to_string(),
            });
        }
        let reuses = head.is_some_and(|h| h.head_reuses_embedding);
        return embedding
            .filter(|_| reuses && !biased)
            .map(|(object, tensor)| (object.clone(), tensor.clone(), None));
    };
    if biased {
        let vocab = vocab.unwrap_or(0);
        let (object, weight, bias) = pair(
            kind,
            tables,
            [&[vocab, hidden], &[vocab]],
            "an output-head bias is",
            defects,
        )?;
        return Some((object, weight, Some(bias)));
    }
    let [weight] = tensors.as_slice() else {
        defects.push(ClosureDefect::ObjectShape {
            object: object.id.clone(),
            detail: format!("expected exactly 1 tensor, found {}", tensors.len()),
        });
        return None;
    };
    if let Some(vocab) = vocab {
        hold_shape(object, weight, &[vocab, hidden], defects);
    }
    Some((object.id.clone(), weight.clone(), None))
}

pub(super) fn hold_shape(
    object: &LogicalObject,
    tensor: &SegmentTensor,
    expected: &[usize],
    defects: &mut Vec<ClosureDefect>,
) {
    if tensor.shape != expected {
        defects.push(ClosureDefect::GeometryMismatch {
            tensor: format!("{}/{}", object.id, tensor.name),
            expected: expected.to_vec(),
            actual: tensor.shape.clone(),
        });
    }
}

/// A norm object of exactly two `[hidden]` tensors, one per leaf.
fn weight_and_bias(
    kind: ObjectKind,
    tables: &BTreeMap<ObjectKind, (&LogicalObject, Vec<SegmentTensor>)>,
    hidden: usize,
    defects: &mut Vec<ClosureDefect>,
) -> Option<(String, SegmentTensor, SegmentTensor)> {
    pair(
        kind,
        tables,
        [&[hidden], &[hidden]],
        "norm biases are",
        defects,
    )
}

/// An object of exactly one `weight` and one `bias` tensor, of `shapes`.
fn pair(
    kind: ObjectKind,
    tables: &BTreeMap<ObjectKind, (&LogicalObject, Vec<SegmentTensor>)>,
    shapes: [&[usize]; 2],
    declared: &str,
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
                "{declared} declared: expected one `weight` and one `bias` tensor, found {:?}",
                tensors.iter().map(|t| t.name.as_str()).collect::<Vec<_>>()
            ),
        });
        return None;
    };
    for (tensor, expected) in [weight, bias].into_iter().zip(shapes) {
        hold_shape(object, tensor, expected, defects);
    }
    Some((object.id.clone(), weight.clone(), bias.clone()))
}
