//! Lowering a whole decoder stack into one scheduling domain (G6c-1).
//!
//! G6b closed one layer. This composes N of them with the hidden state
//! and every layer's KV **resident on the device**, so the host is not in
//! the dependency chain at any point between the first upload and the
//! final readback.
//!
//! That is the entire point of the rung. The interpreter path commits and
//! waits 209 times per Glimmer token, and the measured cost of doing so
//! is queue starvation: ~215-271 us of empty queue before each dispatch,
//! flat in bytes, collapsing to ~57 us at queue depth 32. Here the queue
//! never drains, because nothing needs the host's answer.
//!
//! ## Two structural invariants
//!
//! ```text
//! no wait_until_completed() inside the layer loop
//! no readback / contents() inside the layer loop
//! ```
//!
//! Both are enforced by construction rather than by discipline:
//! [`MetalBackend::encode_stack`] takes an encoder it does not own and
//! returns nothing, so it *cannot* wait or read. The caller commits once,
//! after the whole stack is encoded.
//!
//! ## Per-layer policy is static
//!
//! Muse-Glimmer's 52 layers are 39 sliding(2048)+RoPE and 13 full+NoPE in
//! a 3:1 pattern. Every one of those differences is known before
//! execution begins — they come from the plan, not from anything the
//! stack computes — so encoding them costs no round trip. Note that in
//! *this* model span and position happen to be perfectly correlated
//! (sliding↔RoPE, full↔NoPE); they are independent fields and a caller
//! may combine them freely.
//!
//! ## Checkpoints
//!
//! Localising a divergence inside a 52-layer stream would normally mean
//! reintroducing the readbacks this rung removes. Instead a caller names
//! layers whose output should be *copied to its own device buffer*; all
//! of them are read after the single scheduling domain completes.

use metal::Buffer;

use super::profile::{Stage, StageEncoders};
use super::NormOutput;

use super::attention::{AttnScratch, AttnShape, AttnWeights};
use super::ffn::{FfnScratch, FfnShape, FfnWeights};
use crate::moe_descriptor::MoeExpertDescriptorTable;
use crate::moe_dispatch::MoeScratch;
use crate::MetalBackend;
use larql_compute::MoeLayerWeights;

/// A layer's routed FFN, as the served descriptor MoE path consumes it:
/// the router (a decoder-stack operand) and the expert bank (its own
/// object) resolved to registered regions, with the routing/gate
/// semantics carried on `moe` — the same `MoeLayerWeights` a served
/// `--routed-from` run builds, but assembled from a `RoutedFfnOp` rather
/// than a model family. Scratch and the descriptor table are per layer
/// because the whole stack encodes into one command buffer, so two
/// layers cannot share output buffers.
pub struct RoutedFfnLowering<'a> {
    pub moe: MoeLayerWeights<'a>,
    pub scratch: &'a MoeScratch,
    pub table: &'a MoeExpertDescriptorTable,
    /// Pre-experts norm epsilon (GPT-OSS: the pre-FFN norm's).
    pub eps: f32,
}

/// Gemma 4's hybrid FFN: a dense MLP and a routed expert block in one
/// layer, composed from the same encodes the dense and routed arms use —
/// transcribed from the plan's `HybridFfnOp` (itself HF's
/// `Gemma4TextDecoderLayer`):
///
/// ```text
/// d = post_dense_norm(dense(pre_ffn_norm(r)))
/// e = post_experts_norm(Σ w·expert(pre_experts_norm(r)))     router ← r
/// h' = (r + post_ffn_norm(d + e)) × layer_scale
/// ```
///
/// The router reads the RAW residual through a scale-less RMS norm times
/// `router.scale` times `hidden^-0.5` — folded here into one weighted
/// RMS-norm dispatch whose weight is `router_conditioning =
/// router.scale · hidden^-0.5` (weight offset 0), then projected,
/// softmaxed, top-k'd, renormalised and scaled per expert on the GPU
/// (`encode_moe_router_select` with `renormalize` and a per-expert scale
/// buffer). The experts read `pre_experts_norm(r)` through the descriptor
/// path with a ZERO residual, so the combine yields the bare expert sum.
pub struct HybridFfnLowering<'a> {
    pub dense: FfnWeights<'a>,
    pub dense_shape: FfnShape,
    pub routed: RoutedFfnLowering<'a>,
    /// `router.scale · hidden^-0.5`, `[hidden]`, as an RMS-norm weight.
    pub router_conditioning: &'a Buffer,
    /// `[experts]`, applied to the selected weights after renormalisation.
    pub per_expert_scale: &'a Buffer,
    /// The three branch norms' weights (`[hidden]` each) and their
    /// shared epsilon / offset.
    pub pre_experts_norm: &'a Buffer,
    pub post_dense_norm: &'a Buffer,
    pub post_experts_norm: &'a Buffer,
    pub branch_norm_eps: f32,
    pub branch_norm_weight_offset: f32,
    /// The layer's post-FFN norm (four-norm placement), applied to the
    /// summed branches before the residual add.
    pub post_ffn_norm: Option<super::PostNorm<'a>>,
    /// The whole layer output is multiplied by this after the residual
    /// add. `None` = no such op (not a multiply by one).
    pub layer_scale: Option<f32>,
}

/// A layer's FFN: dense, routed, or both. The stack encoder runs the
/// arm into the same hidden-state slot.
///
/// The dense arm is not boxed: it is the common one, built per layer for
/// every encoded token, and a box would buy nothing but that allocation.
#[allow(clippy::large_enum_variant)]
pub enum LayerFfnLowering<'a> {
    Dense {
        weights: FfnWeights<'a>,
        shape: FfnShape,
    },
    /// Boxed: a routed FFN carries a whole `MoeLayerWeights` (per-expert
    /// slice vectors), several times a dense op's size.
    Routed(Box<RoutedFfnLowering<'a>>),
    Hybrid(Box<HybridFfnLowering<'a>>),
}

/// What a layer's FFN branch reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockOrder {
    /// The stream attention has already written.
    Sequential,
    /// The stream entering the layer, as attention does; both writes then
    /// join it, attention's first.
    Parallel,
}

/// One layer's complete lowering input.
pub struct LayerLowering<'a> {
    /// Dense FFNs only: the routed and hybrid encodes read and write one
    /// residual stream.
    pub order: BlockOrder,
    pub attn: AttnWeights<'a>,
    pub attn_shape: AttnShape,
    pub ffn: LayerFfnLowering<'a>,
    /// This layer's KV cache, `[T, num_kv, head_dim]`. Per layer, and
    /// resident for the whole stack — sharing one across layers would
    /// silently make every layer attend to the last layer's keys.
    pub k_cache: &'a Buffer,
    pub v_cache: &'a Buffer,
    /// This layer's rotary inverse-frequency table (`head_dim/2`
    /// floats), built for ITS position policy and head width — Gemma 4's
    /// sliding and full layers differ in both. A NoPE layer binds any live
    /// buffer (the table is not read).
    pub inv_freq: &'a Buffer,
}

/// Scratch reused by every layer. Allocated once for the stack, not per
/// layer: 52 layers of per-layer allocation is 52 pool round trips of
/// pure overhead, and the buffers are dead the moment the layer ends.
pub struct StackScratch<'a> {
    /// Two `hidden`-sized buffers the hidden state alternates between.
    /// Ping-pong rather than in-place because the residual add reads the
    /// layer input while writing the layer output.
    pub h_a: &'a Buffer,
    pub h_b: &'a Buffer,
    /// Attention intermediates, all `hidden` or `q_rows` sized.
    pub attn_normed: &'a Buffer,
    pub q: &'a Buffer,
    pub gate: &'a Buffer,
    pub concat: &'a Buffer,
    pub gated: &'a Buffer,
    pub attn_out: &'a Buffer,
    pub attn_post: &'a Buffer,
    /// FFN intermediates.
    pub ffn_normed: &'a Buffer,
    pub ffn_gate: &'a Buffer,
    pub ffn_up: &'a Buffer,
    pub ffn_act: &'a Buffer,
    pub ffn_down: &'a Buffer,
    pub ffn_post: &'a Buffer,
    /// Hybrid-FFN intermediates (`hidden` each). `None` when the stack has
    /// no hybrid layer — a dense or routed stack allocates nothing for
    /// them, and a hybrid layer in a stack without them is a caller bug
    /// the encoder refuses loudly.
    pub hybrid: Option<HybridScratch<'a>>,
    /// SPLITK-1 attention partials, sized for this stack's widest op at
    /// its row count. `None` = split-K never dispatched.
    pub splitk: Option<crate::ops::kv_splitk::SplitKScratch<'a>>,
    /// VERIFY-N rung 5a: routed layers run their block as one grouped
    /// expert pass over `rows × top_k` slots. `None` = each row runs the
    /// single-position routed layer at its offset (rung 2).
    pub routed_block: Option<&'a crate::MoeBlockScratch>,
}

/// The hybrid layer's own intermediates.
pub struct HybridScratch<'a> {
    /// The dense branch after its post-norm.
    pub dense_out: &'a Buffer,
    /// The conditioned router input.
    pub router_in: &'a Buffer,
    /// The bare weighted expert sum (combine with a zero residual).
    pub expert_sum: &'a Buffer,
    /// The expert branch after its post-norm.
    pub experts_out: &'a Buffer,
    /// `d + e`.
    pub branch_sum: &'a Buffer,
    /// A `hidden`-sized buffer of zeros, the combine's residual input.
    pub zero: &'a Buffer,
}

/// A layer whose output should be captured, and where to put it.
pub struct Checkpoint<'a> {
    /// Capture the hidden state *after* this layer index completes.
    pub after_layer: usize,
    /// A `hidden`-sized device buffer the caller reads after the command
    /// buffer completes.
    pub into: &'a Buffer,
}

impl MetalBackend {
    /// Encode `layers` back to back into `enc`, hidden state resident
    /// throughout.
    ///
    /// Returns which of the two ping-pong buffers holds the final hidden
    /// state — the caller cannot know without counting layers, and
    /// guessing is a silent off-by-one that returns a whole layer's stale
    /// output.
    ///
    /// Encodes only. No commit, no wait, no readback: the caller owns the
    /// scheduling domain, which is what keeps the queue full.
    pub fn encode_stack<'a>(
        &self,
        encs: &mut dyn StageEncoders,
        h_in: &'a Buffer,
        layers: &[LayerLowering<'_>],
        s: &StackScratch<'a>,
        checkpoints: &[Checkpoint<'_>],
    ) -> &'a Buffer {
        let mut src = h_in;
        for (index, layer) in layers.iter().enumerate() {
            // Alternate destinations so no dispatch writes a buffer an
            // earlier dispatch in the same layer still reads.
            let mid = if std::ptr::eq(src, s.h_a) {
                s.h_b
            } else {
                s.h_a
            };
            let dst = if std::ptr::eq(mid, s.h_a) {
                s.h_b
            } else {
                s.h_a
            };

            let ascratch = AttnScratch {
                normed: s.attn_normed,
                q: s.q,
                k_cache: layer.k_cache,
                v_cache: layer.v_cache,
                gate: s.gate,
                concat: s.concat,
                gated: s.gated,
                attn_out: s.attn_out,
                inv_freq: layer.inv_freq,
                splitk: s.splitk.as_ref(),
            };
            self.encode_attention(encs, src, mid, &layer.attn, &ascratch, &layer.attn_shape);

            let ffn_in = match layer.order {
                BlockOrder::Sequential => mid,
                BlockOrder::Parallel => src,
            };
            assert!(
                layer.order == BlockOrder::Sequential
                    || matches!(layer.ffn, LayerFfnLowering::Dense { .. }),
                "only a dense FFN has a parallel-block lowering"
            );
            let hidden = match &layer.ffn {
                LayerFfnLowering::Dense { weights, shape } => {
                    let fscratch = FfnScratch {
                        normed: s.ffn_normed,
                        gate: s.ffn_gate,
                        up: s.ffn_up,
                        act: s.ffn_act,
                        down: s.ffn_down,
                    };
                    self.encode_plan_ffn_from(encs, ffn_in, mid, dst, weights, &fscratch, shape);
                    shape.hidden
                }
                // The routed FFN reads the post-attention residual (`mid`)
                // and writes `dst = mid + Σ w·expert` — the same slot the
                // dense FFN fills, so the stack schedule is unchanged. The
                // pre-experts norm rides inside the routed encode.
                LayerFfnLowering::Routed(r) => {
                    let enc = encs.stage(Stage::RoutedFfn);
                    self.encode_moe_layer_gpu_route(
                        enc, &r.moe, r.scratch, r.table, mid, dst, r.eps,
                    );
                    hidden_of(&r.moe)
                }
                LayerFfnLowering::Hybrid(h) => {
                    let hs = s
                        .hybrid
                        .as_ref()
                        .expect("a hybrid layer needs the stack's hybrid scratch");
                    let fscratch = FfnScratch {
                        normed: s.ffn_normed,
                        gate: s.ffn_gate,
                        up: s.ffn_up,
                        act: s.ffn_act,
                        down: s.ffn_down,
                    };
                    self.encode_hybrid_ffn(encs, mid, dst, h, &fscratch, hs);
                    h.dense_shape.hidden
                }
            };

            for cp in checkpoints.iter().filter(|c| c.after_layer == index) {
                // A copy, not a readback: the value lands in a device
                // buffer the caller reads *after* the stream completes,
                // so localisation costs no round trip.
                let enc = encs.stage(Stage::Checkpoint);
                self.encode_residual_add(enc, dst, dst, cp.into, hidden, 0.0);
            }
            src = dst;
        }
        src
    }
}

impl MetalBackend {
    /// VERIFY-N: [`Self::encode_stack`] over `rows` consecutive positions
    /// starting at each layer's `attn_shape.position_index`. Every buffer
    /// in `s` holds `rows` positions (`[rows, width]` row-major), as does
    /// `h_in`. Dense and routed FFN layers: a routed layer runs each row's
    /// own route at its offset (bit-identical to `step`), and needs a
    /// pre-experts-norm router input. Hybrid layers are refused by name.
    pub fn encode_stack_rows<'a>(
        &self,
        encs: &mut dyn StageEncoders,
        h_in: &'a Buffer,
        layers: &[LayerLowering<'_>],
        s: &StackScratch<'a>,
        rows: usize,
    ) -> Result<&'a Buffer, String> {
        let mut src = h_in;
        for layer in layers {
            let mid = if std::ptr::eq(src, s.h_a) {
                s.h_b
            } else {
                s.h_a
            };
            let dst = if std::ptr::eq(mid, s.h_a) {
                s.h_b
            } else {
                s.h_a
            };
            let ascratch = AttnScratch {
                normed: s.attn_normed,
                q: s.q,
                k_cache: layer.k_cache,
                v_cache: layer.v_cache,
                gate: s.gate,
                concat: s.concat,
                gated: s.gated,
                attn_out: s.attn_out,
                inv_freq: layer.inv_freq,
                splitk: s.splitk.as_ref(),
            };
            if layer.order == BlockOrder::Parallel
                && !matches!(layer.ffn, LayerFfnLowering::Dense { .. })
            {
                return Err("only a dense FFN has a parallel-block lowering".into());
            }
            self.encode_attention_rows(
                encs,
                src,
                mid,
                &layer.attn,
                &ascratch,
                s.attn_post,
                &layer.attn_shape,
                rows,
            )?;
            match &layer.ffn {
                LayerFfnLowering::Dense { weights, shape } => {
                    let fscratch = FfnScratch {
                        normed: s.ffn_normed,
                        gate: s.ffn_gate,
                        up: s.ffn_up,
                        act: s.ffn_act,
                        down: s.ffn_down,
                    };
                    let ffn_in = match layer.order {
                        BlockOrder::Sequential => mid,
                        BlockOrder::Parallel => src,
                    };
                    self.encode_plan_ffn_rows_from(
                        encs, ffn_in, mid, dst, weights, &fscratch, s.ffn_post, shape, rows,
                    )?;
                }
                // Each row runs the single-position routed layer at its byte
                // offset of the block: its own route, the same dispatches,
                // one scratch reused under the serial encoder. Bit-identical
                // to `step` row by row; experts are not yet amortised
                // across the rows that share them.
                LayerFfnLowering::Routed(r) => {
                    self.routed_rows_supported(&r.moe)?;
                    let enc = encs.stage(Stage::RoutedFfn);
                    if let Some(block) = s.routed_block {
                        self.encode_moe_layer_rows(
                            enc,
                            &r.moe,
                            r.scratch,
                            block,
                            r.table,
                            (mid, dst),
                            rows,
                            r.eps,
                        )?;
                        src = dst;
                        continue;
                    }
                    let row_bytes = (hidden_of(&r.moe) * std::mem::size_of::<f32>()) as u64;
                    for i in 0..rows as u64 {
                        self.encode_moe_layer_gpu_route_at(
                            enc,
                            &r.moe,
                            r.scratch,
                            r.table,
                            (mid, i * row_bytes),
                            (dst, i * row_bytes),
                            r.eps,
                        );
                    }
                }
                LayerFfnLowering::Hybrid(_) => {
                    return Err("multi-position stack has no hybrid-FFN lowering \
                                (dense and routed layers only)"
                        .into());
                }
            }
            src = dst;
        }
        Ok(src)
    }
}

impl StackScratch<'_> {
    /// Buffers the attention half needs, so a caller allocating scratch
    /// cannot silently under-size one and read past it.
    pub const ATTENTION_BUFFERS: usize = 7;
    /// Buffers the FFN half needs.
    pub const FFN_BUFFERS: usize = 6;
    /// Buffers a hybrid layer needs on top of the FFN half.
    pub const HYBRID_BUFFERS: usize = 6;
}

impl MetalBackend {
    /// Encode one hybrid FFN layer from `mid` (the post-attention
    /// residual) into `dst` — see [`HybridFfnLowering`] for the program.
    fn encode_hybrid_ffn(
        &self,
        encs: &mut dyn StageEncoders,
        mid: &Buffer,
        dst: &Buffer,
        h: &HybridFfnLowering<'_>,
        fscratch: &FfnScratch<'_>,
        hs: &HybridScratch<'_>,
    ) {
        let hidden = h.dense_shape.hidden;
        let x_experts = h.routed.scratch.x_buf.clone();
        // A-5b rung 2c: the three norms of `mid` — pre-FFN (into the
        // dense branch's `normed`), pre-experts (into the MoE staging
        // buffer; its zero tail serves a padded row width exactly as the
        // served path's does) and the router conditioning
        // (rms_no_weight(r)·scale·hidden^-0.5 as one weighted norm,
        // offset 0) — share one reduction when they share `eps`; they
        // are three serialised ~11 µs reductions otherwise.
        let enc = encs.stage(Stage::FfnNorms);
        let pre_ffn = h
            .dense
            .norm
            .as_ref()
            .expect("a hybrid layer's dense half carries a pre-FFN norm");
        let one_eps = pre_ffn.is_plain_rms()
            && pre_ffn.eps == h.branch_norm_eps
            && crate::lowering::nvfp4_residual_fusion_enabled();
        if one_eps {
            self.encode_rms_norm_multi(
                enc,
                mid,
                hidden,
                h.branch_norm_eps,
                &[
                    NormOutput {
                        weight: pre_ffn.weight,
                        offset: pre_ffn.weight_offset,
                        out: fscratch.normed,
                    },
                    NormOutput {
                        weight: h.pre_experts_norm,
                        offset: h.branch_norm_weight_offset,
                        out: &x_experts,
                    },
                    NormOutput {
                        weight: h.router_conditioning,
                        offset: 0.0,
                        out: hs.router_in,
                    },
                ],
            );
        } else {
            crate::stages::input_norm::encode_f32(
                enc,
                &self.norms.rms_norm_pipeline,
                mid,
                0,
                h.pre_experts_norm,
                &x_experts,
                0,
                hidden,
                h.branch_norm_eps,
                h.branch_norm_weight_offset,
            );
            crate::stages::input_norm::encode_f32(
                enc,
                &self.norms.rms_norm_pipeline,
                mid,
                0,
                h.router_conditioning,
                hs.router_in,
                0,
                hidden,
                h.branch_norm_eps,
                0.0,
            );
        }
        // Dense branch: d = post_dense_norm(dense(pre_ffn_norm(r))).
        let enc = encs.stage(Stage::DenseFfn);
        if one_eps {
            self.encode_plan_ffn_branch_prenormed(enc, &h.dense, fscratch, &h.dense_shape);
        } else {
            self.encode_plan_ffn_branch(enc, mid, &h.dense, fscratch, &h.dense_shape);
        }
        crate::stages::input_norm::encode_f32(
            enc,
            &self.norms.rms_norm_pipeline,
            fscratch.down,
            0,
            h.post_dense_norm,
            hs.dense_out,
            0,
            hidden,
            h.branch_norm_eps,
            h.branch_norm_weight_offset,
        );
        let moe = &h.routed.moe;
        let w_buf = self.bufs.get_f32(moe.router_proj);
        let enc = encs.stage(Stage::Router);
        let logits =
            self.encode_moe_router_logits(enc, &w_buf, hs.router_in, None, moe.num_experts, hidden);
        let (ids, weights) = self.encode_moe_router_select(
            enc,
            &logits,
            Some(h.per_expert_scale),
            moe.num_experts,
            moe.top_k,
            true,
        );
        // Experts over pre_experts_norm(r), combined onto a ZERO residual:
        // the bare weighted sum lands in `expert_sum`.
        let enc = encs.stage(Stage::Experts);
        self.encode_experts_and_combine_descriptor_x_buf(
            enc,
            &x_experts,
            moe,
            h.routed.scratch,
            h.routed.table,
            &ids,
            &weights,
            hs.zero,
            hs.expert_sum,
        );
        let enc = encs.stage(Stage::FfnOut);
        crate::stages::input_norm::encode_f32(
            enc,
            &self.norms.rms_norm_pipeline,
            hs.expert_sum,
            0,
            h.post_experts_norm,
            hs.experts_out,
            0,
            hidden,
            h.branch_norm_eps,
            h.branch_norm_weight_offset,
        );
        // d + e, then the layer's post-FFN norm and the residual add.
        self.encode_residual_add(
            enc,
            hs.dense_out,
            hs.experts_out,
            hs.branch_sum,
            hidden,
            1.0,
        );
        self.encode_branch_norm_then_residual(
            enc,
            mid,
            hs.branch_sum,
            dst,
            h.post_ffn_norm.as_ref(),
            hidden,
            h.dense_shape.residual_scale.unwrap_or(1.0),
        );
        if let Some(scale) = h.layer_scale {
            self.encode_scale_vector(enc, dst, hidden, scale);
        }
    }
}

/// Hidden width a routed layer writes — the router projection's input
/// width (`[num_experts, hidden]`).
fn hidden_of(moe: &MoeLayerWeights<'_>) -> usize {
    moe.router_proj.len() / moe.num_experts.max(1)
}
