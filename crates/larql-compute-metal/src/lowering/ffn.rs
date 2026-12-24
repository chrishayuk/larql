//! Lowering a plan's dense FFN into one encoder (VINDEX3-G6b).
//!
//! The first fragment of a `LayerOpPlan` to be lowered, chosen because it
//! is self-contained — norm in, hidden-sized vector out, no KV cache and
//! no position policy — and because it is roughly three quarters of
//! Glimmer's weight bytes.
//!
//! Deliberately literal. Every operation the plan states gets its own
//! encoder action, in plan order:
//!
//! ```text
//! h ─ pre_ffn_norm ─┬─ gate proj ─┐
//!                   └─ up proj ───┴─ SiLU-GLU ─ down proj ─ post_ffn_norm ─ residual ─ h'
//! ```
//!
//! An ungated FFN has no gate projection: `up ─ activation ─ down`, the
//! activation reading the up branch alone. Either form may carry
//! projection biases, each added right after its projection.
//!
//! The post-FFN norm is present only under four-norm placement, and it
//! normalises the **branch output before** the residual add — not the
//! summed hidden state after it.
//!
//! No fusion yet. A fused activation+down kernel exists for Q4_K/Q6_K and
//! would be faster, but it would also make the correspondence between the
//! plan and the encoded work harder to check, and this rung's job is to
//! establish that correspondence. Fusion is a later, separately-judged
//! change.
//!
//! `stages::ffn::encode_gated` is not reused: it dispatches on
//! `larql_compute::QuantFormat`, which has no NVFP4 variant, so routing a
//! plan through it would mean either lying about the format or extending
//! the serving path's enum for a format it does not serve.

use metal::{Buffer, ComputeCommandEncoderRef};

use super::profile::{Stage, StageEncoders};

use super::{
    nvfp4_residual_fusion_enabled, nvfp4_segment, LoweredMatrix, LoweredNorm, MatmulRowsTarget,
    MatvecOperands, MatvecTarget, PostNorm,
};
use crate::MetalBackend;

/// The weight streams one dense FFN reads, already resident.
pub struct FfnWeights<'a> {
    /// `None` = an ungated FFN, which must carry an
    /// [`FfnActivation::Ungated`] and vice versa.
    pub gate: Option<LoweredMatrix<'a>>,
    pub up: LoweredMatrix<'a>,
    pub down: LoweredMatrix<'a>,
    /// Projection biases (f32), added right after their projection:
    /// `up_bias` before the activation, `down_bias` before the post-norm
    /// and the residual. `None` = the plan carries none.
    pub up_bias: Option<&'a Buffer>,
    pub down_bias: Option<&'a Buffer>,
    /// The pre-FFN norm. `None` = absent: the branch reads its input as it
    /// is.
    pub norm: Option<LoweredNorm<'a>>,
    /// The norm after the branch, on its output or on the stream it
    /// joined. `None` = absent.
    pub post_norm: Option<PostNorm<'a>>,
}

/// Device scratch the lowered FFN needs. Caller-owned so the whole layer
/// (later, the whole token) can allocate once and reuse across layers
/// rather than churning the pool per operation.
pub struct FfnScratch<'a> {
    /// `hidden` floats — normalised input.
    pub normed: &'a Buffer,
    /// `intermediate` floats each.
    pub gate: &'a Buffer,
    pub up: &'a Buffer,
    pub act: &'a Buffer,
    /// `hidden` floats — down-projection output, before the residual.
    pub down: &'a Buffer,
}

/// Geometry and judged semantics, straight off the plan.
pub struct FfnShape {
    pub hidden: usize,
    pub intermediate: usize,
    /// The activation, from the plan's `FfnOp`, each its own kernel.
    pub activation: FfnActivation,
    /// The plan's residual-scale op (`LayerPlan::residual_scale`), as on
    /// `AttnShape`. `None` = the op is absent.
    pub residual_scale: Option<f32>,
}

/// What fills the activation slot: a gate/up COMBINE the lowering has a
/// kernel for, or — on an FFN with no gate — a plain nonlinearity.
///
/// Named for the nonlinearity because for most arms that is all it is.
/// `SituGlu` is a whole combine — Kimi-K3's SiTU-GLU carries
/// its own parameters and does not read a nonlinearity beside it — which
/// is the same fold `larql_compute::MoeGateRule` performs, and for the
/// same reason: a layer must carry ONE combine rule rather than a policy
/// and an activation that can disagree.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FfnActivation {
    Silu,
    GeluTanh,
    /// `beta*tanh(g/beta)*sigmoid(g) * linear_beta*tanh(u/linear_beta)`,
    /// the `situ_glu` kernel. `linear_beta: None` leaves the up branch
    /// untouched — a different function, not an infinite bound.
    SituGlu {
        beta: f32,
        linear_beta: Option<f32>,
    },
    /// No gate: the nonlinearity over the up branch alone.
    Ungated(PlainActivation),
}

/// The nonlinearities an ungated FFN can apply. The two GELUs are
/// different functions, not two precisions of one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlainActivation {
    Silu,
    /// The tanh approximation.
    GeluTanh,
    /// The exact, error-function form.
    Gelu,
}

impl MetalBackend {
    /// Encode `h' = h + down(act(gate(norm(h))) * up(norm(h)))`, or
    /// `h' = h + down(act(up(norm(h))))` for an ungated FFN.
    ///
    /// `h_in` and `h_out` may be the same buffer only if the caller is
    /// certain no dispatch reads `h_in` after `h_out` is written; the
    /// residual reads both, so they must differ.
    pub fn encode_plan_ffn(
        &self,
        encs: &mut dyn StageEncoders,
        h_in: &Buffer,
        h_out: &Buffer,
        w: &FfnWeights<'_>,
        s: &FfnScratch<'_>,
        shape: &FfnShape,
    ) {
        self.encode_plan_ffn_from(encs, h_in, h_in, h_out, w, s, shape);
    }

    /// [`Self::encode_plan_ffn`] with the branch reading `x` and its output
    /// joining `h_in`: `h_out = h_in + ffn(x)`. A parallel block's FFN
    /// reads the stream entering the layer, not the one attention wrote.
    ///
    /// `x` and `h_out` may be the same buffer: the only dispatch that
    /// writes `h_out` is the last, and nothing in it reads `x`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_plan_ffn_from(
        &self,
        encs: &mut dyn StageEncoders,
        x: &Buffer,
        h_in: &Buffer,
        h_out: &Buffer,
        w: &FfnWeights<'_>,
        s: &FfnScratch<'_>,
        shape: &FfnShape,
    ) {
        // A-5b rung 2a: under two-norm placement the residual add folds
        // into the down-projection write (bit-identical), one dispatch
        // fewer per layer. Four-norm placement keeps the branch norm.
        let fused_down = match (w.post_norm.as_ref(), w.down_bias) {
            (None, None) if shape.residual_scale.is_none() && nvfp4_residual_fusion_enabled() => {
                nvfp4_segment(&w.down, h_out, 0, shape.hidden)
            }
            _ => None,
        };
        // Each projection is its own stage so the profiler prices the
        // GEMVs apart from the norms, the combine and the residual around
        // them (`ffn.dense` keeps that glue); production's
        // `SingleEncoder` ignores the marks.
        let enc = encs.stage(Stage::DenseFfn);
        // 1. pre-FFN norm.
        let x = self.encode_pre_norm(enc, w.norm.as_ref(), x, s.normed, shape.hidden);
        let enc = encs.stage(Stage::FfnGateUp);
        self.encode_gate_up(enc, x, w, s, shape);
        let enc = encs.stage(Stage::DenseFfn);
        self.encode_ffn_activation(enc, w, s, shape, shape.intermediate);
        let enc = encs.stage(Stage::FfnDown);
        match fused_down {
            Some(seg) => {
                // `_sliced` carries the segment's byte offsets. `down`
                // is a whole-buffer resident today, so both forms agree
                // — but the plain call silently DISCARDS the offsets
                // (MatvecOperands has no field for them), so the moment
                // dense FFN operands are co-located the way attention's
                // now are, this would bind at offset 0 and compute a
                // different matrix's rows with the residual added on
                // top: finite, plausible, wrong. Same defect that was
                // live on the o-proj path.
                self.encode_nvfp4_matvec_residual_sliced(
                    enc,
                    &MatvecOperands {
                        packed: seg.packed,
                        scales: seg.scales,
                        x: s.act,
                        out: h_out,
                        out_offset: 0,
                        n: shape.hidden,
                        k: shape.intermediate,
                    },
                    seg.tensor_scale,
                    h_in,
                    seg.packed_offset,
                    seg.scales_offset,
                );
            }
            None => {
                // 4. down projection.
                self.encode_ffn_down(enc, w, s, shape);
                let enc = encs.stage(Stage::DenseFfn);
                // 5. the residual, scaled by the plan's residual-scale op
                //    when it carries one (Granite `residual_multiplier`),
                //    with the post-FFN norm on its declared side of it.
                self.encode_branch_norm_then_residual(
                    enc,
                    h_in,
                    s.down,
                    h_out,
                    w.post_norm.as_ref(),
                    shape.hidden,
                    shape.residual_scale.unwrap_or(1.0),
                );
            }
        }
    }

    /// The FFN branch alone — `s.down = down(act(gate(norm(h))) *
    /// up(norm(h)))`, no post-norm, no residual — so a hybrid layer can
    /// normalise and sum it with the expert branch before the layer's own
    /// post-FFN norm.
    pub fn encode_plan_ffn_branch(
        &self,
        enc: &ComputeCommandEncoderRef,
        h_in: &Buffer,
        w: &FfnWeights<'_>,
        s: &FfnScratch<'_>,
        shape: &FfnShape,
    ) {
        self.encode_plan_ffn_gate_up_act(enc, h_in, w, s, shape);
        // 4. down projection.
        self.encode_ffn_down(enc, w, s, shape);
    }

    /// The branch from an input that is ALREADY pre-normed into
    /// `s.normed` (a hybrid layer's multi-norm wrote it): gate/up,
    /// activation, down into `s.down`.
    pub fn encode_plan_ffn_branch_prenormed(
        &self,
        enc: &ComputeCommandEncoderRef,
        w: &FfnWeights<'_>,
        s: &FfnScratch<'_>,
        shape: &FfnShape,
    ) {
        self.encode_gate_up_act(enc, s.normed, w, s, shape);
        self.encode_ffn_down(enc, w, s, shape);
    }

    /// Step 4: the down projection and its bias, into `s.down`.
    fn encode_ffn_down(
        &self,
        enc: &ComputeCommandEncoderRef,
        w: &FfnWeights<'_>,
        s: &FfnScratch<'_>,
        shape: &FfnShape,
    ) {
        self.encode_matvec(
            enc,
            &w.down,
            &MatvecTarget {
                x: s.act,
                out: s.down,
                out_offset: 0,
                n: shape.hidden,
                k: shape.intermediate,
            },
        );
        if let Some(bias) = w.down_bias {
            self.encode_bias_add(enc, s.down, 0, bias, shape.hidden);
        }
    }

    /// Steps 1–3 of the branch: pre-norm, gate/up, activation into
    /// `s.act` — shared by the plain branch and the residual-fused down.
    fn encode_plan_ffn_gate_up_act(
        &self,
        enc: &ComputeCommandEncoderRef,
        h_in: &Buffer,
        w: &FfnWeights<'_>,
        s: &FfnScratch<'_>,
        shape: &FfnShape,
    ) {
        // 1. pre-FFN norm.
        let x = self.encode_pre_norm(enc, w.norm.as_ref(), h_in, s.normed, shape.hidden);
        self.encode_gate_up_act(enc, x, w, s, shape);
    }

    /// Steps 2–3: gate/up over `x`, activation into `s.act`.
    fn encode_gate_up_act(
        &self,
        enc: &ComputeCommandEncoderRef,
        x: &Buffer,
        w: &FfnWeights<'_>,
        s: &FfnScratch<'_>,
        shape: &FfnShape,
    ) {
        self.encode_gate_up(enc, x, w, s, shape);
        self.encode_ffn_activation(enc, w, s, shape, shape.intermediate);
    }

    /// Step 2: the gate (when there is one) and up projections over `x`,
    /// then the up bias.
    fn encode_gate_up(
        &self,
        enc: &ComputeCommandEncoderRef,
        x: &Buffer,
        w: &FfnWeights<'_>,
        s: &FfnScratch<'_>,
        shape: &FfnShape,
    ) {
        // 2. gate and up projections. Independent of each other, and the
        //    serial encoder still orders them after the norm that feeds
        //    them. A-5b: both NVFP4 → one dispatch.
        let gate_segment = w
            .gate
            .as_ref()
            .and_then(|gate| nvfp4_segment(gate, s.gate, 0, shape.intermediate));
        match (
            gate_segment,
            nvfp4_segment(&w.up, s.up, 0, shape.intermediate),
        ) {
            (Some(g), Some(u)) => self.encode_nvfp4_matvec_segments(enc, x, shape.hidden, &[g, u]),
            _ => {
                if let Some(gate) = &w.gate {
                    self.encode_matvec(
                        enc,
                        gate,
                        &MatvecTarget {
                            x,
                            out: s.gate,
                            out_offset: 0,
                            n: shape.intermediate,
                            k: shape.hidden,
                        },
                    );
                }
                self.encode_matvec(
                    enc,
                    &w.up,
                    &MatvecTarget {
                        x,
                        out: s.up,
                        out_offset: 0,
                        n: shape.intermediate,
                        k: shape.hidden,
                    },
                );
            }
        }
        if let Some(bias) = w.up_bias {
            self.encode_bias_add(enc, s.up, 0, bias, shape.intermediate);
        }
    }

    /// Step 3: the combine of `s.gate` and `s.up` — or the plain
    /// nonlinearity over `s.up` — into `s.act`, by the plan's own rule,
    /// over `len` elements (every position of a block at once).
    fn encode_ffn_activation(
        &self,
        enc: &ComputeCommandEncoderRef,
        w: &FfnWeights<'_>,
        s: &FfnScratch<'_>,
        shape: &FfnShape,
        len: usize,
    ) {
        assert_eq!(
            w.gate.is_none(),
            matches!(shape.activation, FfnActivation::Ungated(_)),
            "an FFN without a gate takes a plain nonlinearity and one with a gate a combine; \
             got {:?}",
            shape.activation
        );
        match shape.activation {
            FfnActivation::SituGlu { beta, linear_beta } => {
                crate::kernels::ffn::bind_situ_glu(
                    enc,
                    &self.ffn.situ_glu_pipeline,
                    (s.gate, 0),
                    (s.up, 0),
                    (s.act, 0),
                    len as u32,
                    beta,
                    linear_beta,
                    // The dense FFN's biases, when it has any, are already
                    // in `s.gate`/`s.up` — this lowering adds them through
                    // the `bias_add` kernel after each projection, not in
                    // the combine — so there is nothing staged for the
                    // combine to drop.
                    false,
                );
                super::dispatch_linear(enc, &self.ffn.situ_glu_pipeline, len);
            }
            FfnActivation::Ungated(plain) => {
                let pipeline = match plain {
                    PlainActivation::Silu => &self.ffn.silu_pipeline,
                    PlainActivation::GeluTanh => &self.ffn.gelu_tanh_pipeline,
                    PlainActivation::Gelu => &self.ffn.gelu_exact_pipeline,
                };
                encode_elementwise(enc, pipeline, &[s.up, s.act], len);
            }
            FfnActivation::Silu | FfnActivation::GeluTanh => {
                let geglu = match shape.activation {
                    FfnActivation::GeluTanh => &self.ffn.geglu_gelu_tanh_pipeline,
                    _ => &self.ffn.geglu_pipeline,
                };
                encode_elementwise(enc, geglu, &[s.gate, s.up, s.act], len);
            }
        }
    }
}

impl MetalBackend {
    /// VERIFY-N: the dense FFN over `rows` positions, hidden states
    /// `[rows, hidden]` in and out — pre-norm per row, gate/up/down as
    /// multi-position matmuls (each weight stream read once for the
    /// block), the combine as one elementwise dispatch over every row,
    /// then the post-norm per row and one residual add.
    ///
    /// `s` holds `rows` positions in every buffer; `post_scratch` is
    /// `[rows, hidden]`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_plan_ffn_rows(
        &self,
        encs: &mut dyn StageEncoders,
        h_in: &Buffer,
        h_out: &Buffer,
        w: &FfnWeights<'_>,
        s: &FfnScratch<'_>,
        post_scratch: &Buffer,
        shape: &FfnShape,
        rows: usize,
    ) -> Result<(), String> {
        self.encode_plan_ffn_rows_from(encs, h_in, h_in, h_out, w, s, post_scratch, shape, rows)
    }

    /// VERIFY-N: [`Self::encode_plan_ffn_from`] over `rows` positions.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_plan_ffn_rows_from(
        &self,
        encs: &mut dyn StageEncoders,
        x: &Buffer,
        h_in: &Buffer,
        h_out: &Buffer,
        w: &FfnWeights<'_>,
        s: &FfnScratch<'_>,
        post_scratch: &Buffer,
        shape: &FfnShape,
        rows: usize,
    ) -> Result<(), String> {
        let enc = encs.stage(Stage::DenseFfn);
        let x = self.encode_pre_norm_rows(enc, w.norm.as_ref(), x, s.normed, shape.hidden, rows);
        let gate = w.gate.as_ref().map(|gate| (gate, s.gate));
        for (m, out) in gate.into_iter().chain([(&w.up, s.up)]) {
            self.encode_matmul_rows(
                enc,
                m,
                &MatmulRowsTarget {
                    x,
                    x_offset: 0,
                    out,
                    out_offset: 0,
                    n: shape.intermediate,
                    k: shape.hidden,
                    rows,
                },
            )?;
        }
        if let Some(bias) = w.up_bias {
            self.encode_bias_add_rows(enc, s.up, bias, shape.intermediate, rows);
        }
        self.encode_ffn_activation(enc, w, s, shape, rows * shape.intermediate);
        self.encode_matmul_rows(
            enc,
            &w.down,
            &MatmulRowsTarget {
                x: s.act,
                x_offset: 0,
                out: s.down,
                out_offset: 0,
                n: shape.hidden,
                k: shape.intermediate,
                rows,
            },
        )?;
        if let Some(bias) = w.down_bias {
            self.encode_bias_add_rows(enc, s.down, bias, shape.hidden, rows);
        }
        self.encode_branch_norm_then_residual_rows(
            enc,
            h_in,
            s.down,
            h_out,
            w.post_norm.as_ref(),
            post_scratch,
            shape.hidden,
            rows,
            shape.residual_scale.unwrap_or(1.0),
        );
        Ok(())
    }
}

/// Elementwise kernel over `bufs` (inputs then output) with a trailing
/// `uint` length — the shape `geglu_silu`, `silu` and their siblings share.
fn encode_elementwise(
    enc: &ComputeCommandEncoderRef,
    pipeline: &metal::ComputePipelineState,
    bufs: &[&Buffer],
    len: usize,
) {
    enc.set_compute_pipeline_state(pipeline);
    for (i, b) in bufs.iter().enumerate() {
        enc.set_buffer(i as u64, Some(*b), 0);
    }
    let n = len as u32;
    super::set_u32(enc, bufs.len() as u64, n);
    super::dispatch_linear(enc, pipeline, len);
}
