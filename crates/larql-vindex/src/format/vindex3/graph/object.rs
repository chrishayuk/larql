//! Logical objects, their representations, and physical source bindings.

use serde::{Deserialize, Serialize};

/// What a logical object *is* in the execution graph. The vocabulary is
/// architectural, not familial — any decoder has a stack, most have an
/// embedding and a head; a perception component has a tower and an adapter;
/// a drafter has a feature projector implementing its tap interface.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObjectKind {
    /// Token embedding table.
    Embedding,
    /// A learned absolute position table (`wpe`), whose row `p` is added to
    /// the token embedding at position `p` — the operand of the head
    /// surface's `input_position` declaration. Its own object rather than
    /// a second tensor inside [`Self::Embedding`]: the two tables are
    /// different operations (a token lookup and a position lookup), and an
    /// embedding object holding both would leave the op plan to tell them
    /// apart by name.
    PositionEmbedding,
    /// The weight and bias of the norm between the token table and the
    /// first layer (BLOOM's `word_embeddings_layernorm`) — the operands of
    /// a head surface whose `embedding_norm` is `affine`.
    EmbeddingNorm,
    /// `[hidden, embedding]`: takes a token row to the stack's width
    /// (OPT's `project_in`). Present iff the head surface declares a
    /// `projected_width`.
    InputProjection,
    /// `[embedding, hidden]`: takes the stack's output to the head's width
    /// (OPT's `project_out`). Present iff `InputProjection` is.
    OutputProjection,
    /// `[vocab, layers × width]`: one row per token, cut into a slice for
    /// each layer (Gemma 4's `embed_tokens_per_layer`). Placed, like the two
    /// below, only on a model that declares the stream.
    LayerInputTable,
    /// `[layers × width, hidden]`: the stream's other half, projected from
    /// the token embedding.
    LayerInputProjection,
    /// `[width]`: the norm of each projected slice.
    LayerInputNorm,
    /// The per-layer transformer stack (attention + FFN + norms).
    DecoderStack,
    /// The final norm before the output head.
    FinalNorm,
    /// The vocabulary projection.
    OutputHead,
    /// A perception encoder stack (incl. its own norms/patch machinery).
    PerceptionTower,
    /// The projection(s) adapting perception output into the consumer.
    PerceptionAdapter,
    /// The fusion/projection implementing the consumer side of a
    /// hidden-state interface (e.g. a drafter's tap-fusion projector).
    FeatureProjector,
    /// The routed experts of a decoder stack — every layer's expert bank
    /// as one logical object, bound per layer (`model.layers.{L}.mlp.
    /// experts`), carved out of the stack by binding specificity (see
    /// [`most_specific_owner`]). Its own object because it is the unit
    /// residency, representation choice and remote placement address; the
    /// stack keeps the router, which is dense.
    ExpertBank,
    /// The Sinkhorn hyper-connection HEAD's own operands
    /// (`hc_head_{fn,base,scale}`): the reduction that collapses the
    /// residual bundle to one vector before the final norm and output
    /// head, on a component whose declared residual topology is
    /// `ResidualTopology::HyperConnection`. Its own object because it is
    /// neither a layer operand (not layer-shaped, and a different
    /// operation from a site's — see
    /// [`super::roles::HcHeadOperand`]) nor part of the single-tensor
    /// final norm or output head. Placed ONLY under the declaration:
    /// the same three bare names on a single-stream component stay
    /// unplaced, with the disagreement named.
    HyperConnectionHead,
    /// The attention-residual EXIT's operand pair
    /// (`output_attn_res_{norm,proj}`): the reduction that collapses the
    /// stack's prefix sum and its block-boundary snapshots to the one
    /// vector the final norm and output head read, on a component whose
    /// declared residual topology is
    /// [`ResidualTopology::AttentionResidual`](larql_models::config::ResidualTopology::AttentionResidual).
    ///
    /// **One object binding TWO tensors**, which is the whole point of
    /// it. Before this object existed the `[hidden]` norm was swept into
    /// the component's [`Self::FinalNorm`] by a generic `norm` name
    /// fragment — leaving a "single tensor" object holding two — while
    /// the `[1, hidden]` projection beside it matched no fragment at all
    /// and stayed unplaced. Byte placement was complete and ownership
    /// was wrong, and only the op plan's `single(FinalNorm)` check could
    /// have seen it. The pair belongs to one operation and is owned as
    /// one thing.
    ///
    /// Placed ONLY under the declaration, the hyper-connection head's
    /// rule: the same two names on a single-stream component stay
    /// unplaced with the disagreement named.
    AttentionResidualExit,
}

impl ObjectKind {
    /// Snake-case name, doubling as the object-id suffix.
    pub fn name(self) -> &'static str {
        match self {
            Self::Embedding => "embedding",
            Self::PositionEmbedding => "position_embedding",
            Self::EmbeddingNorm => "embedding_norm",
            Self::InputProjection => "input_projection",
            Self::OutputProjection => "output_projection",
            Self::LayerInputTable => "layer_input_table",
            Self::LayerInputProjection => "layer_input_projection",
            Self::LayerInputNorm => "layer_input_norm",
            Self::DecoderStack => "decoder_stack",
            Self::FinalNorm => "final_norm",
            Self::OutputHead => "output_head",
            Self::PerceptionTower => "perception_tower",
            Self::PerceptionAdapter => "perception_adapter",
            Self::FeatureProjector => "feature_projector",
            Self::ExpertBank => "expert_bank",
            Self::HyperConnectionHead => "hyper_connection_head",
            Self::AttentionResidualExit => "attention_residual_exit",
        }
    }
}

/// One logical operand of the execution graph.
///
/// Identity is conceptual (`draft.target_feature_projector`); everything
/// physical hangs off [`SourceBinding`]s and [`Representation`]s, so a
/// second materialisation never changes what the object *is*.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LogicalObject {
    /// `{component}.{kind}` — stable, conceptual, unique in the graph.
    pub id: String,
    /// Component this object belongs to (a [`super::Component::id`]).
    pub component: String,
    pub kind: ObjectKind,
    /// Physical tensors implementing this object, by name prefix. Multiple
    /// bindings are normal — a tower binds its layers, pre/post norms and
    /// patch machinery as one logical stack.
    pub source_bindings: Vec<SourceBinding>,
    /// Materialisations of this object. At minimum the canonical one.
    pub representations: Vec<Representation>,
    /// Tensors kept byte for byte that no operation may bind.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub retained: Vec<RetainedTensor>,
}

/// A tensor the checkpoint ships and the model never reads. It is kept so
/// the source stays recoverable, and carries the reason it is unreachable,
/// which closure holds the graph to.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetainedTensor {
    /// Name within the object, as its segment spells it.
    pub tensor: String,
    pub reason: RetainedReason,
}

/// Why a [`RetainedTensor`] is unreachable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RetainedReason {
    /// Layer `layer` reads another layer's keys and values, so its own
    /// projections of them are never run.
    ShadowedByKvSource { layer: usize },
}

/// Where an object's bytes physically come from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceBinding {
    /// Artifact (inventory) name holding the tensors.
    pub artifact: String,
    /// Tensor-name prefix within that artifact (`model.vision_tower.layers`).
    pub tensor_prefix: String,
    pub tensors: usize,
    pub bytes: u64,
}

/// One materialisation of a logical object.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Representation {
    /// Storage encoding, verbatim from the source (`BF16`, `Q6_K`, …).
    pub encoding: String,
    pub fidelity: Fidelity,
}

/// Whether a representation is the reference or an approximation of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Fidelity {
    /// Bit-authoritative: what the release ships as ground truth.
    Canonical,
    /// A lossy re-encoding selected by a profile.
    Approximate,
}

impl LogicalObject {
    /// Whether `tensor` is kept here without being executable.
    pub fn retains(&self, tensor: &str) -> bool {
        self.retained.iter().any(|kept| kept.tensor == tensor)
    }
}

impl SourceBinding {
    /// Whether `source_name` is this binding's prefix itself or lies under
    /// it at a segment boundary (`model.layers` owns `model.layers.0.x`,
    /// not `model.layers_extra.0`).
    pub fn covers(&self, source_name: &str) -> bool {
        source_name == self.tensor_prefix
            || source_name
                .strip_prefix(&self.tensor_prefix)
                .is_some_and(|rest| rest.starts_with('.'))
    }
}

/// The object owning `source_name` of `artifact`: among every binding of
/// every object into that artifact that covers the name, the one with the
/// **longest** prefix wins. The artifact is part of the question because two
/// checkpoints in one system routinely spell the same tensor name, and a
/// deeper binding into one says nothing about the other's bytes. This is
/// the single membership rule of the graph — it lets an expert bank bound
/// at `model.layers.3.mlp.experts` carve its tensors out of a stack bound
/// at `model.layers` with no exclusion lists, and it is what encode, verify
/// and the operand tables all consult so none can disagree.
pub fn most_specific_owner<'a>(
    objects: impl IntoIterator<Item = &'a LogicalObject>,
    artifact: &str,
    source_name: &str,
) -> Option<&'a LogicalObject> {
    objects
        .into_iter()
        .filter_map(|object| {
            object
                .source_bindings
                .iter()
                .filter(|b| b.artifact == artifact && b.covers(source_name))
                .map(|b| b.tensor_prefix.len())
                .max()
                .map(|depth| (depth, object))
        })
        .max_by_key(|(depth, _)| *depth)
        .map(|(_, object)| object)
}
