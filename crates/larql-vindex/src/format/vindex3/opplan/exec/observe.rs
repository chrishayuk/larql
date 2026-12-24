//! Observation points on the canonical decode step (LQL-2 TRACE).
//!
//! There is exactly one semantic execution path; TRACE and any other
//! observer **subscribe to it** — nothing re-enacts the plan to emit
//! events. [`DecodeSession::step_observed`] fires these events at the
//! step's existing operation boundaries and computes exactly what
//! [`step`] computes: the parity gate demands the observed and
//! unobserved paths stay bit-identical, so an observer can never
//! change arithmetic or execution order.
//!
//! The structural events are deliberately coarse: layer and sublayer
//! boundaries and the head's logits. Finer taps arrive the same way —
//! more events and borrowed records on the one executor, never a
//! second traversal: operand inputs (sensitivity), the topology site
//! records (waves 19 and K3-ATTNRES-1), and the carrier writes
//! themselves (V3-OBS-1, `docs/v3-obs-1-carrier-observation.md`).
//!
//! [`DecodeSession::step_observed`]: super::decode::DecodeSession::step_observed
//! [`step`]: super::decode::DecodeSession::step

use super::address::CarrierAddress;
use super::hyper_connection::{Bundle, SinkhornSplit};
use super::intervene::InterventionKind;
use super::intervene_heads::HeadInterventionKind;

/// One decode step's observation events, in execution order.
///
/// Non-exhaustive on purpose: finer taps arrive as new variants
/// (routing, operand reads, representation resolution, refusals), and
/// a consumer in another crate that renders what it knows must keep
/// compiling when the executor learns to say more.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum StepEvent {
    /// The token was embedded at this absolute position.
    Embedded { position: usize },
    /// A layer's attention sublayer completed (residual add included).
    AttentionDone { layer: usize },
    /// A layer's FFN sublayer completed (residual add and any layer
    /// scale included) — the layer boundary.
    FfnDone { layer: usize },
    /// The output head priced the vocabulary for this position.
    Logits { vocab: usize },
    /// A sublayer's output was written into the residual carrier
    /// (V3-OBS-1) — the write itself, as distinct from the sublayer's
    /// completion: `AttentionDone` and `FfnDone` are boundaries and fire
    /// on every layer, whereas this fires once per write the layer's
    /// program actually performs (a mixer-only layer writes once). On
    /// every carrier form; the values precede it, on
    /// [`StepObserver::carrier_write`] for a single stream or on the
    /// form's own site record for a bundle or a history.
    CarrierWrite {
        layer: usize,
        site: SublayerSite,
        carrier: CarrierForm,
    },
    /// V3-HEAD-OBS-1: this layer's attention emitted one head record per
    /// query head on this step, before its write. Fires only when the
    /// observer asked for heads.
    HeadsObserved { layer: usize, heads: usize },
    /// V3-HEAD-OBS-1: this layer's attention has no softmax heads (a
    /// state-space or linear-attention family, or a softmax family this
    /// rung does not tap), so the write above it has no head
    /// decomposition. Fires only when the observer asked for heads; the
    /// receipt names the layer as uncovered.
    HeadsUncovered { layer: usize },
    /// V3-INTERVENE-1: an intervention fired on this site's write. Fires
    /// BEFORE the write's record and its structural event, so a reader of
    /// that record knows its `after` is not the branch's own.
    Intervened {
        layer: usize,
        site: SublayerSite,
        kind: InterventionKind,
    },
    /// V3-INTERVENE-2: a head intervention fired on this head's `ctx_h`,
    /// inside the attention kernel — after the (uninintervened) head
    /// record fired (J3), before the gate multiply, `o_proj` and the
    /// post-attention norm. Fires before the attention site's own
    /// `CarrierWrite`, whose `delta` then reflects the model's own
    /// response to the change.
    HeadIntervened {
        layer: usize,
        head: usize,
        kind: HeadInterventionKind,
    },
    /// V3-INTERVENE-3: a value-row intervention changed the V row this
    /// position leaves in the cache for `kv_head`, after the position's
    /// own read (V1). Fires after the layer's head records and before
    /// the attention site's `CarrierWrite`.
    CacheRowIntervened {
        row: super::intervene_rows::CacheRow,
        layer: usize,
        kv_head: usize,
        kind: super::intervene_rows::CacheRowKind,
    },
}

/// The form the residual carrier takes at a write (V3-OBS-1, property
/// C3). Named on the structural event so a structure-only consumer can
/// count writes per form, and so no consumer infers the topology from
/// which value record happened to arrive.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CarrierForm {
    /// One `[hidden]` vector; the write is a residual add.
    Single,
    /// A hyper-connected bundle; the write is the site's expansion.
    Bundle,
    /// An attention-residual prefix plus its snapshot history; the write
    /// is `History::write`, which adds OR replaces.
    History,
}

/// One carrier state transition, named the same way by the decode and
/// the batch traversal (RESIDUAL-BUS-1 T1, `docs/residual-bus-1.md`).
///
/// A kind, not a value: the values stay on each topology's own borrowed
/// record (`CarrierWriteRecord`, `HcSiteRecord`, the attention-residual
/// records) so no form is collapsed into another (T5). What this adds is
/// that every change to the carrier the next operation reads is named,
/// including the two the records left implicit: a boundary's prefix
/// RESET, and whether a history write added or replaced.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CarrierTransition {
    /// The carrier entering the first executed layer: the embedding after
    /// its scale and norm, or an external carrier at a layer-range entry.
    Enter,
    /// `after = before + delta` on a single stream. The hyper-connection
    /// bypass control, which lands the delta in stream 0 alone, is also
    /// an add and is named as one.
    Add { site: SublayerSite },
    /// A hyper-connection site's stage-five update: every stream carried
    /// forward through `comb` and the delta scattered by `post`. Not an
    /// add.
    HcUpdate { site: SublayerSite },
    /// An attention-residual site's write into the prefix.
    HistoryWrite {
        site: SublayerSite,
        mode: HistoryWriteMode,
    },
    /// A block boundary appended a snapshot to the history.
    HistorySnapshot,
    /// A block boundary reset the prefix; the next write replaces it.
    HistoryReset,
    /// An intervention acted on the written carrier (decode only, T9).
    Intervene {
        site: SublayerSite,
        kind: InterventionKind,
    },
    /// The whole carrier replaced by its norm, after this site's write
    /// (post-residual placement: `h = norm(h + branch(h))`).
    Normalise { site: SublayerSite },
    /// The layer's read of the per-token input stream added to the carrier,
    /// after the FFN site's write and before the layer scalar.
    LayerInput,
    /// The whole carrier multiplied by the layer scalar, after the FFN
    /// site's write.
    Scale,
}

/// The carrier a layer hands on, from the one its last write left: the
/// input-stream read added, then the layer scalar.
pub fn leaving<'a>(
    carrier: &'a [f32],
    layer_input: Option<&[f32]>,
    layer_scale: Option<f32>,
) -> std::borrow::Cow<'a, [f32]> {
    if layer_input.is_none() && layer_scale.is_none() {
        return carrier.into();
    }
    let mut next = carrier.to_vec();
    if let Some(delta) = layer_input {
        next.iter_mut().zip(delta).for_each(|(v, d)| *v += d);
    }
    if let Some(scale) = layer_scale {
        next.iter_mut().for_each(|v| *v *= scale);
    }
    next.into()
}

/// What a history write did to the prefix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HistoryWriteMode {
    /// The delta was added into an existing prefix.
    Add,
    /// A boundary had reset the prefix, so the delta became it.
    Replace,
}

/// One single-stream carrier write, borrowed at the write (V3-OBS-1).
///
/// `delta` is the branch output AS ADDED — after the sublayer's
/// post-norm and residual-delta scale where the plan has them — and
/// `after` is the carrier once the add has landed. `before` is not
/// carried: the add is in place, and copying the carrier first would
/// cost the unobserved path what observation must not. A consumer
/// chains instead — a write's `before` is what the previous write left,
/// [`Self::leaving`] (its `after`, normalised or scaled where the
/// program does either), and the first link is
/// [`StepObserver::entering_carrier`].
///
/// At an intervened site (V3-INTERVENE-1, the `Intervened` event
/// precedes this record) `delta` is `after − before`: the rounded write
/// including the patch, which is not the branch output the unintervened
/// record carries (`fl(before + d) − before ≠ d`). An intervention that
/// left the carrier bit-identical to the unpatched write is not a write
/// and reports the branch's own `delta`, so a no-op plan is bit-identical
/// on the record. A reader that wants the branch output at an intervened
/// site subtracts the patch itself.
#[derive(Debug, Clone, Copy)]
pub struct CarrierWriteRecord<'a> {
    pub layer: usize,
    pub site: SublayerSite,
    pub position: usize,
    pub delta: &'a [f32],
    pub after: &'a [f32],
    /// The per-layer scalar the executor multiplies the WHOLE carrier by
    /// after this write and before the layer boundary (Gemma 4
    /// `layer_scalar`), on the FFN site of a component that declares
    /// one; `None` where the program has no such scale. Carried so the
    /// layer output `layer_scale * after` is reconstructable and the
    /// batch path's `post_layer`, captured after the scale, is
    /// comparable.
    pub layer_scale: Option<f32>,
    /// The carrier once the block's own norm has replaced it, on a
    /// component whose norms act on the carrier (post-residual placement);
    /// `None` where no norm does. `after` stays the sum the write
    /// produced, so `before + delta == after` holds on every record, and a
    /// consumer that chains from `after` on such a component is chaining
    /// from a vector the next operation never reads.
    pub normalised: Option<&'a [f32]>,
    /// What the layer's read of the per-token input stream adds to the
    /// carrier after this write and before `layer_scale`, on the FFN site of
    /// a component that declares one. `after` does not include it.
    pub layer_input: Option<&'a [f32]>,
}

impl<'a> CarrierWriteRecord<'a> {
    /// The carrier the next operation reads: `after`, once this layer's
    /// carrier norm, input-stream read and layer scalar have acted on it.
    pub fn leaving(&self) -> std::borrow::Cow<'a, [f32]> {
        leaving(
            self.normalised.unwrap_or(self.after),
            self.layer_input,
            self.layer_scale,
        )
    }
}

/// Where in a layer an activation was taken.
///
/// `q/k/v` read the attention input; `gate/up` read the FFN input. Legacy
/// screens reconstruct down's input offline and verify it against FfnOutput.
/// Calibration instead opts into [`StepObserver::ffn_down_input`], which borrows
/// the actual intermediate consumed by the executing backend.
///
/// `o_proj` is the exception and is *not* covered: its input is the
/// attention core's output, which never surfaces at this boundary. A
/// consumer must exclude `o_proj` rather than approximate it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputSite {
    /// Normalised residual entering attention — input to q, k and v.
    Attention,
    /// Normalised residual entering the FFN — input to gate and up.
    Ffn,
    /// The FFN sublayer's own output, before any post-norm or residual
    /// scaling.
    ///
    /// Not an input, and present for one reason: it is the control that
    /// proves `down_proj`'s reconstructed input is the executor's. A
    /// screen that reconstructs `act(gate(x)) ⊙ up(x)` can check itself by
    /// multiplying through `down_proj` and comparing here — so the
    /// reconstruction is verified rather than believed.
    FfnOutput,
}

/// Which of a transformer block's two sublayers a residual site wraps.
///
/// Topology-neutral on purpose: hyper-connections and attention
/// residuals both put a site at each of these two places, and a name
/// belonging to one of them would have had to be duplicated for the
/// other. `HcSite` remains as an alias so wave 19's call sites read as
/// they did.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SublayerSite {
    Attention,
    Ffn,
}

pub use SublayerSite as HcSite;

/// One block-boundary event of the attention-residual topology
/// (K3-ATTNRES-1, transition 2a) — the THIRD contract point of a site.
///
/// Its own record, and not a field of the site record beside it, for two
/// reasons the freeze names. Layer 0 emits no attention-site record at
/// all, so an event carried on that record would be invisible exactly
/// where the schedule's first event happens; and the claim under test is
/// an ORDERING one — the attention site reads the set this event has not
/// yet extended, and the mlp site reads the set it has — which needs the
/// event to be a thing in the stream rather than an annotation on
/// something else.
#[derive(Debug, Clone, Copy)]
pub struct AttnResBoundaryRecord<'a> {
    pub layer: usize,
    pub position: usize,
    pub snapshots_before: usize,
    pub snapshots_after: usize,
    /// The vector appended. The reference snapshots the ENTERING prefix
    /// state, and two of the rung's controls perturb exactly this, so it
    /// is recorded rather than assumed.
    pub value: &'a [f32],
    /// The layer's entering prefix, so a witness can assert the equality
    /// rather than trusting the caller passed the right vector.
    pub entering_prefix: &'a [f32],
}

/// One attention-residual site's intermediate state at one position.
///
/// Distinct from [`HcSiteRecord`] rather than a generalisation of it:
/// that record carries a `SinkhornSplit`, which this topology has no
/// analogue of, and this one carries candidate counts and a snapshot
/// count, which that topology has no analogue of. A shared record would
/// have been a union with two empty halves.
///
/// **The counts are load-bearing, not diagnostics.** The rung's oracle
/// measured two of the topology's six properties at a divergence of
/// EXACTLY zero — softmax over one candidate is the identity, so layer
/// 0's skipped attention site computes what a regularised always-run
/// site computes; and the mlp site's guard never fires because no site
/// in the schedule ever sees an empty set. Neither can be caught by any
/// value comparison at any geometry. They are caught HERE, by which
/// records exist and what they count, or they are not caught at all.
#[derive(Debug, Clone, Copy)]
pub struct AttnResSiteRecord<'a> {
    pub layer: usize,
    pub site: SublayerSite,
    pub position: usize,
    /// Snapshots plus the prefix — never fewer than two anywhere in the
    /// reference's schedule.
    pub candidate_count: usize,
    /// The size of the set this reduction ACTUALLY read. At a boundary
    /// layer's attention site this is the count before the event, which
    /// is the whole ordering claim of the topology.
    pub snapshot_count_before: usize,
    /// The distribution over candidates. A single-stream traversal has
    /// no such object, so its existence is what says the topology ran.
    pub probs: &'a [f32],
    /// `probs @ candidates` over the RAW candidates — the vector the
    /// branch consumes, before the site's pre-norm.
    pub mixed_vector: &'a [f32],
    /// The prefix entering the site, and the prefix after the branch's
    /// delta was written. At a boundary layer's attention site the
    /// second is the branch output alone, because the event reset the
    /// first.
    pub prefix_before: &'a [f32],
    pub prefix_after: &'a [f32],
}

/// One hyper-connection site's intermediate state at one position
/// (wave 19a) — the values that exist ONLY if the bundle traversal ran.
///
/// A single-stream traversal of the same plan produces every other tap
/// this module offers; none of them can say whether the Sinkhorn split
/// happened. This record can: the split is stage two's output, the
/// reduced vector is what the ordinary operator actually saw, the
/// branch output is what the expansion consumed, and the bundle after
/// the update is what the next site reads. A witness holding the
/// bundle that entered the site can recompute every one of them.
///
/// Borrowed, like [`StepObserver::operand_input`]: the executor does not
/// clone its state to be observed.
#[derive(Debug, Clone, Copy)]
pub struct HcSiteRecord<'a> {
    pub layer: usize,
    pub site: HcSite,
    pub position: usize,
    /// Stage two's `pre`, `post` and `comb`.
    pub split: &'a SinkhornSplit,
    /// Stage three's `[hidden]` vector — the branch's input, before the
    /// site's pre-norm.
    pub reduced: &'a [f32],
    /// The `[hidden]` delta the update consumed: the branch's output
    /// after its post-norm and residual scaling, where the plan has them.
    pub branch_output: &'a [f32],
    /// The bundle after stage five.
    pub bundle_out: &'a Bundle,
}

/// A subscriber to the canonical step's observation points.
pub trait StepObserver {
    fn event(&mut self, event: StepEvent);

    /// Request the actual dense FFN intermediate consumed by down projection.
    /// Unsupported backends/FFN kinds refuse; no reconstruction is substituted.
    fn wants_ffn_down_input(&self, _layer: usize) -> bool {
        false
    }

    fn ffn_down_input(&mut self, _layer: usize, _values: &[f32]) {}

    /// Observe an operand input's values. Separate from [`event`] so the
    /// values are borrowed rather than cloned into an event: capturing
    /// second moments needs to read the vector, not own it.
    ///
    /// [`event`]: Self::event
    fn operand_input(&mut self, _layer: usize, _site: InputSite, _values: &[f32]) {}

    /// Observe the `[hidden]` vector entering layer 0 — the embedding
    /// after its scale and norm, before any topology replicates or
    /// wraps it (V3-OBS-1, property C6): the first link of the carrier
    /// chain. Fired once per step, after `Embedded`. Default: ignore.
    fn entering_carrier(&mut self, _position: usize, _values: &[f32]) {}

    /// Observe one single-stream carrier write (V3-OBS-1). Fired once per
    /// write the program performs on a single-stream component,
    /// immediately after the add and before the `CarrierWrite` event.
    /// Bundle and history writes deliver their values through their own
    /// site records instead. Default: ignore.
    fn carrier_write(&mut self, _record: CarrierWriteRecord<'_>) {}

    /// Observe one carrier transition at its address (RESIDUAL-BUS-1 T1,
    /// RESIDUAL-BUS-2 A1): fired at every change to the carrier, on every
    /// form, after the change has landed. The batch traversal names the
    /// same transitions, at the same addresses, through
    /// `PlaneEvent::Transition`.
    fn transition(&mut self, _address: CarrierAddress, _transition: CarrierTransition) {}

    /// Observe one hyper-connection site's intermediate state. Fired
    /// only on a hyper-connected component, once per site per layer per
    /// step, immediately after the site's update and before the
    /// sublayer's completion event. Default: ignore.
    fn hyper_connection_site(&mut self, _record: HcSiteRecord<'_>) {}

    /// Observe one attention-residual site's intermediate state. Fired
    /// only on a component that declares the topology, and only where
    /// the reference REDUCES: layer 0's attention site emits nothing,
    /// because the reference does not reduce there. That absence is the
    /// observation. Default: ignore.
    fn attention_residual_site(&mut self, _record: AttnResSiteRecord<'_>) {}

    /// Observe one block-boundary event, fired between the attention
    /// site's reduction and the attention branch — the point in the
    /// schedule that wave 19's two-point site seam cannot express.
    /// Default: ignore.
    fn attention_residual_boundary(&mut self, _record: AttnResBoundaryRecord<'_>) {}

    /// V3-HEAD-OBS-1: ask for one [`AttentionHeadRecord`] per query head
    /// at every softmax attention write. Off by default; an observer
    /// that asks on a backend that cannot serve heads is refused before
    /// the first token executes, never handed a partial capture.
    fn wants_attention_heads(&self) -> bool {
        false
    }

    /// Narrow an armed head capture to selected layer/position pairs. The
    /// default is [`Self::wants_attention_heads`], every softmax write.
    /// A capture-cost filter only: it may not alter execution arithmetic,
    /// and admission still judges [`Self::wants_attention_heads`].
    fn wants_attention_heads_at(&self, _layer: usize, _position: usize) -> bool {
        self.wants_attention_heads()
    }

    /// One query head's distribution and mixed value, borrowed from
    /// inside the kernel between aggregation and the output gate. Fires
    /// only when [`Self::wants_attention_heads`] is true, once per head,
    /// before the layer's `HeadsObserved` event and its attention write.
    fn attention_head(&mut self, _layer: usize, _record: AttentionHeadRecord<'_>) {}

    /// The attention branch after the output projection and bias, before
    /// a declared post-attention norm or residual-delta scale: the
    /// reconstruction authority for norm-aware head replay, where the
    /// per-head `W_O` contributions must sum to this value. Borrowed and
    /// observation-only, like [`Self::attention_head`]. Default: ignore.
    fn attention_output(&mut self, _layer: usize, _position: usize, _values: &[f32]) {}

    /// The `[hidden]` vector the output head reads at the whole-stack
    /// exit: the final-normed carrier, or the carrier itself where the
    /// image declares no final norm (PREC-DIAG-1 E0a). Fired once per
    /// step, before the head runs and before `Logits`; not fired on an
    /// image without a head. Borrowed and observation-only. Default:
    /// ignore.
    fn head_input(&mut self, _position: usize, _values: &[f32]) {}
}

/// One query head at one attention write (V3-HEAD-OBS-1, property A2):
/// what the kernel actually computed, borrowed where it computed it.
pub struct AttentionHeadRecord<'a> {
    pub position: usize,
    /// The query head.
    pub head: usize,
    /// The KV head it was bound to: `head / (num_q_heads / num_kv_heads)`.
    pub kv_head: usize,
    /// The first source position this head could read: zero on a full
    /// span, `position + 1 − window` on a sliding span past its window.
    /// Positions before it are ABSENT from `weights`, never zero.
    pub source_start: usize,
    /// The distribution over `source_start..=position`, after the score
    /// scale, the softcap and the sink where the plan declares them.
    pub weights: &'a [f32],
    /// The mass the sink took, so `weights.sum() + sink == 1`; zero on a
    /// plan without sinks.
    pub sink: f32,
    /// `ctx_h = Σ_t weights[t] · v_h[t]`: the head's mixed value before the
    /// output gate, before `o_proj`, before the post-attention norm and
    /// before any layer scale. `head_dim` wide.
    pub values: &'a [f32],
    /// The activated output gate for this head's slice, where the plan
    /// declares one — what multiplies `values` before `o_proj`. `None`
    /// where the plan declares no gate.
    pub gate: Option<&'a [f32]>,
    /// The KV head's value rows at the attended sources, `head_dim` wide
    /// each, indexed by `t − source_start`, so a per-source split
    /// `Σ_t weights[t] · source_values[t]` is computable from the record
    /// alone (property A3). Same length as `weights`.
    pub source_values: &'a [&'a [f32]],
    /// The conditioned query slice this head scored with, `head_dim` wide
    /// (after any q-norm and RoPE the plan declares).
    pub query: &'a [f32],
    /// The KV head's conditioned key rows at the attended sources,
    /// aligned one-for-one with [`Self::source_values`].
    pub source_keys: &'a [&'a [f32]],
    /// PREC-DIAG-1 E0a: this head's query slice after any q-norm and
    /// query scale but BEFORE position encoding — the rotation's input,
    /// `head_dim` wide. Carried only by the decode step's projection
    /// (`attention_step_observed`); `None` on the batch path and on any
    /// path that does not keep it. A copy taken before the rotation
    /// runs: the rotation itself is unchanged.
    pub query_unpositioned: Option<&'a [f32]>,
    /// The fresh key at `position` for this head's KV head, at the same
    /// point as [`Self::query_unpositioned`]: after any k-norm, before
    /// position encoding. Its rotated form is the last entry of
    /// [`Self::source_keys`].
    pub key_unpositioned: Option<&'a [f32]>,
}

/// Build and fire one [`AttentionHeadRecord`] per query head — ONE place,
/// called by every backend's kernel between aggregation and the gate
/// multiply (V3-HEAD-OBS-1, property A1), so no backend spells the record
/// differently. `concat` is the pre-gate aggregation, `kept` the per-head
/// distributions in head order, `activated_gate` the activated gate over
/// `concat`'s layout where the plan declares one.
#[allow(clippy::too_many_arguments)]
pub(super) fn fire_head_records<'k>(
    tap: &mut dyn FnMut(AttentionHeadRecord<'_>),
    position: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    source_start: usize,
    has_sinks: bool,
    concat: &[f32],
    kept: &[Vec<f32>],
    activated_gate: Option<&[f32]>,
    query: &[f32],
    key_of: impl Fn(usize) -> &'k [f32],
    value_of: impl Fn(usize) -> &'k [f32],
) {
    let group = num_q_heads / num_kv_heads;
    for (head, weights) in kept.iter().enumerate() {
        let kv_head = head / group;
        let sink = if has_sinks {
            1.0 - weights.iter().sum::<f32>()
        } else {
            0.0
        };
        let source_values: Vec<&[f32]> = (source_start..=position)
            .map(|t| &value_of(t)[kv_head * head_dim..(kv_head + 1) * head_dim])
            .collect();
        let source_keys: Vec<&[f32]> = (source_start..=position)
            .map(|t| &key_of(t)[kv_head * head_dim..(kv_head + 1) * head_dim])
            .collect();
        tap(AttentionHeadRecord {
            position,
            head,
            kv_head,
            source_start,
            weights,
            sink,
            values: &concat[head * head_dim..(head + 1) * head_dim],
            gate: activated_gate.map(|g| &g[head * head_dim..(head + 1) * head_dim]),
            source_values: &source_values,
            query: &query[head * head_dim..(head + 1) * head_dim],
            source_keys: &source_keys,
            query_unpositioned: None,
            key_unpositioned: None,
        });
    }
}

/// PREC-DIAG-1 E0a: one position's Q and K as the projection held them
/// immediately before position encoding (after any q/k norm and query
/// scale), copied — never moved — so the rotation that follows runs on
/// the same buffer it always does. Only the decode step's projection
/// fills one, and only when a head tap is armed.
#[derive(Debug, Default, Clone)]
pub(super) struct UnpositionedQk {
    pub(super) q: Vec<f32>,
    pub(super) k: Vec<f32>,
}

impl UnpositionedQk {
    /// Copy the pre-rotation buffers.
    pub(super) fn keep(&mut self, q: &[f32], k: &[f32]) {
        self.q.clear();
        self.q.extend_from_slice(q);
        self.k.clear();
        self.k.extend_from_slice(k);
    }

    /// Run `body` with `tap` — wrapped by [`Self::attach`] when both a tap
    /// and a kept copy are present, passed through unchanged otherwise.
    pub(super) fn run_attached<R>(
        kept: Option<&Self>,
        head_dim: usize,
        tap: Option<&mut dyn FnMut(AttentionHeadRecord<'_>)>,
        body: impl FnOnce(Option<&mut dyn FnMut(AttentionHeadRecord<'_>)>) -> R,
    ) -> R {
        match (tap, kept) {
            (Some(tap), Some(kept)) => {
                let mut attached = kept.attach(head_dim, tap);
                body(Some(&mut attached))
            }
            (tap, _) => body(tap),
        }
    }

    /// Hand `tap` each record with this position's unrotated query and
    /// key slices attached for the record's own head and KV head. The
    /// record is otherwise passed through untouched.
    pub(super) fn attach<'t>(
        &'t self,
        head_dim: usize,
        tap: &'t mut dyn FnMut(AttentionHeadRecord<'_>),
    ) -> impl FnMut(AttentionHeadRecord<'_>) + 't {
        move |record: AttentionHeadRecord<'_>| {
            let q = &self.q[record.head * head_dim..(record.head + 1) * head_dim];
            let k = &self.k[record.kv_head * head_dim..(record.kv_head + 1) * head_dim];
            tap(AttentionHeadRecord {
                query_unpositioned: Some(q),
                key_unpositioned: Some(k),
                ..record
            })
        }
    }
}

/// The default subscriber: observes nothing. [`DecodeSession::step`]
/// is `step_observed` with this observer, so the unobserved path is
/// the observed path by construction.
///
/// [`DecodeSession::step`]: super::decode::DecodeSession::step
pub struct NoopObserver;

impl StepObserver for NoopObserver {
    fn event(&mut self, _event: StepEvent) {}
}

/// Convenience subscriber: records every event, for tests and for
/// consumers that render after the step completes.
#[derive(Default)]
pub struct RecordingObserver {
    pub events: Vec<StepEvent>,
}

impl StepObserver for RecordingObserver {
    fn event(&mut self, event: StepEvent) {
        self.events.push(event);
    }
}
