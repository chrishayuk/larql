//! The staged expert block's dispatches: gate/up, combine, down.
//!
//! Shared by the routed dispatch and the pre-selected (shard) entry point, so
//! an expert format or combine rule has one Metal encoding, not one per caller.

use super::*;
use crate::MetalBackend;
use metal::*;
use std::ffi::c_void;

impl MetalBackend {
    /// The gate/up combine kernel for plain `act(gate) * up` gating.
    pub(super) fn gated_activation_pipeline(
        &self,
        activation: larql_compute::Activation,
    ) -> &ComputePipelineState {
        if activation.gate_up_is_gelu_tanh() {
            &self.ffn.geglu_gelu_tanh_pipeline
        } else {
            &self.ffn.geglu_pipeline
        }
    }

    /// Encode `valid_count` staged experts from `scratch` into `enc`, leaving
    /// their outputs in `scratch.expert_outs`.
    ///
    /// The caller has admitted `scratch.format` for staging and `gate_rule`
    /// for this registry: a refusal raised here would drop a live encoder,
    /// which aborts the process.
    pub(super) fn encode_staged_experts(
        &self,
        enc: &ComputeCommandEncoderRef,
        scratch: &MoeScratch,
        gate_rule: larql_compute::MoeGateRule,
        valid_count: usize,
        stage_biases: bool,
    ) {
        let MoeScratch {
            hidden,
            inter,
            inter_padded,
            ..
        } = *scratch;

        // ── Gate + up matvecs over all valid_count experts at once ────
        // Both staging buffers are one uniform-stride matrix of
        // `valid_count × inter` rows at `weight_cols` columns, so a single
        // dispatch (per projection) covers every selected expert.
        let n_rows = (valid_count * inter) as u32;
        let k_cols = scratch.weight_cols as u32;
        match scratch.format {
            larql_compute::QuantFormat::Q6_K => {
                // Two plain q6k_matvec dispatches. A fused Q6_K gate+up twin
                // of `q4k_ffn_gate_up` does not exist yet; at these shapes
                // the second dispatch costs ~µs against ~44 MB of weight
                // reads, so fusion is a tuning item, not a correctness one.
                let kh = &self.quant.q6k_matvec_pipeline;
                let tgs = (valid_count as u64 * inter as u64).div_ceil(kh.rows_per_tg);
                for (w_buf, out_buf) in [
                    (&scratch.gate_buf, &scratch.g_out),
                    (&scratch.up_buf, &scratch.u_out),
                ] {
                    enc.set_compute_pipeline_state(&kh.state);
                    enc.set_buffer(0, Some(w_buf), 0);
                    enc.set_buffer(1, Some(&scratch.x_buf), 0);
                    enc.set_buffer(2, Some(out_buf), 0);
                    enc.set_bytes(3, 4, &n_rows as *const u32 as *const c_void);
                    enc.set_bytes(4, 4, &k_cols as *const u32 as *const c_void);
                    enc.dispatch_thread_groups(
                        MTLSize::new(tgs, 1, 1),
                        MTLSize::new(kh.threads_per_tg, 1, 1),
                    );
                }
            }
            larql_compute::QuantFormat::Q4_K | larql_compute::QuantFormat::Q4_KF => {
                // Q4_K: the fused gate+up kernel. Geometry travels with the
                // `KernelHandle`; no shader-module ROWS_PER_TG re-imports.
                let gate_up_kh = &self.ffn.q4k_ffn_gate_up_pipeline;
                let tgs = (valid_count as u64 * inter as u64).div_ceil(gate_up_kh.rows_per_tg);
                enc.set_compute_pipeline_state(&gate_up_kh.state);
                enc.set_buffer(0, Some(&scratch.gate_buf), 0);
                enc.set_buffer(1, Some(&scratch.up_buf), 0);
                enc.set_buffer(2, Some(&scratch.x_buf), 0);
                enc.set_buffer(3, Some(&scratch.g_out), 0);
                enc.set_buffer(4, Some(&scratch.u_out), 0);
                enc.set_bytes(5, 4, &n_rows as *const u32 as *const c_void);
                enc.set_bytes(6, 4, &k_cols as *const u32 as *const c_void);
                enc.dispatch_thread_groups(
                    MTLSize::new(tgs * 2, 1, 1),
                    MTLSize::new(gate_up_kh.threads_per_tg, 1, 1),
                );
            }
            // Refused before staging by the assert above; this arm can only
            // be reached by a change that widens that assert without adding
            // a kernel here.
            other => unreachable!("moe_dispatch: staged admission refuses {other:?}"),
        }

        // ── Gate-rule activation per expert (strided to inter_padded) ──
        // Gate/up output is packed at stride `inter`; activation must land at
        // stride `inter_padded` because down reads `K = inter_padded`. One
        // small dispatch per expert with the right offsets gets us strided
        // output without a new shader. valid_count × ~5µs ≪ allocation cost.
        //
        // The kernel comes from the layer's typed `MoeGateRule` — the same
        // authority the CPU paths combine under — so a Silu model can no
        // longer silently run the GELU kernel, and ClampedGlu (GPT-OSS)
        // gets its own kernel with the bias slots bound.
        let inter_u32 = inter as u32;
        for e in 0..valid_count {
            let g_offset = (e * inter * 4) as u64;
            let u_offset = (e * inter * 4) as u64;
            let a_offset = (e * inter_padded * 4) as u64;
            match gate_rule {
                // Refused at admission by
                // `kernels::ffn::expert_activation_supported`, which
                // owns the reason. The backstop stays for any path that
                // does not come through that gate — and must never be
                // the thing that reports it, because a panic here
                // leaves the encoder unended.
                larql_compute::MoeGateRule::ClampedGated { .. } => {
                    unreachable!("{}", crate::kernels::ffn::CLAMPED_GATED_REFUSAL)
                }
                larql_compute::MoeGateRule::ClampedGlu { limit, alpha } => {
                    let has_bias: u32 = u32::from(stage_biases);
                    let b_offset = (e * inter * 4) as u64;
                    enc.set_compute_pipeline_state(&self.ffn.clamped_glu_bias_pipeline);
                    enc.set_buffer(0, Some(&scratch.g_out), g_offset);
                    enc.set_buffer(1, Some(&scratch.u_out), u_offset);
                    enc.set_buffer(2, Some(&scratch.act_buf), a_offset);
                    enc.set_bytes(3, 4, &inter_u32 as *const u32 as *const c_void);
                    enc.set_buffer(4, Some(&scratch.gate_bias_buf), b_offset);
                    enc.set_buffer(5, Some(&scratch.up_bias_buf), b_offset);
                    enc.set_bytes(6, 4, &has_bias as *const u32 as *const c_void);
                    enc.set_bytes(7, 4, &limit as *const f32 as *const c_void);
                    enc.set_bytes(8, 4, &alpha as *const f32 as *const c_void);
                }
                larql_compute::MoeGateRule::SituGlu { beta, linear_beta } => {
                    crate::kernels::ffn::bind_situ_glu(
                        enc,
                        &self.ffn.situ_glu_pipeline,
                        (&scratch.g_out, g_offset),
                        (&scratch.u_out, u_offset),
                        (&scratch.act_buf, a_offset),
                        inter_u32,
                        beta,
                        linear_beta,
                        stage_biases,
                    );
                }
                larql_compute::MoeGateRule::Gated(activation) => {
                    enc.set_compute_pipeline_state(self.gated_activation_pipeline(activation));
                    enc.set_buffer(0, Some(&scratch.g_out), g_offset);
                    enc.set_buffer(1, Some(&scratch.u_out), u_offset);
                    enc.set_buffer(2, Some(&scratch.act_buf), a_offset);
                    enc.set_bytes(3, 4, &inter_u32 as *const u32 as *const c_void);
                }
            }
            enc.dispatch_threads(
                MTLSize::new(inter as u64, 1, 1),
                MTLSize::new(
                    crate::kernels::DISPATCH_TG_MAX_THREADS.min(inter as u64),
                    1,
                    1,
                ),
            );
        }

        // ── Down projection per expert ────────────────────────────────
        let n_out = hidden as u32;
        let k_in = inter_padded as u32;
        // Pull dispatch geometry from the bound pipeline so this works for
        // both the 4sg and 8sg variants of the matvec — hardcoding the
        // 4sg constants while dispatching the 8sg pipeline (the production
        // default since 2026-04-28) leaves simdgroups 4..7 unscheduled and
        // only writes rows 0..3 of each TG's 8-row range. See the matching
        // fix in `trait_impl/quant_matvec.rs::q4k_matvec`.
        let (down_kh, down_binding) = self.quant.expert_matvec_for(scratch.format);
        // The staged path memcpys expert payloads into scratch buffers; it has
        // no scratch for a second stream and no binding to reach one. A
        // split-scale bank therefore serves through the zero-copy route only,
        // which refuses at its own resolution step rather than arriving here.
        assert_eq!(
            down_binding,
            crate::kernels::quant::ExpertScaleBinding::InlineScales,
            "moe_dispatch: {:?} is a split-scale format and cannot be staged; \
             it serves through the zero-copy route, which requires the layer's \
             expert regions to be registered",
            scratch.format,
        );
        let down_tgs = (hidden as u64).div_ceil(down_kh.rows_per_tg);

        for e in 0..valid_count {
            let act_offset = (e * inter_padded * 4) as u64;
            let out_offset = (e * hidden * 4) as u64;
            enc.set_compute_pipeline_state(&down_kh.state);
            enc.set_buffer(0, Some(&scratch.down_bufs[e]), 0);
            enc.set_buffer(1, Some(&scratch.act_buf), act_offset);
            enc.set_buffer(2, Some(&scratch.expert_outs), out_offset);
            enc.set_bytes(3, 4, &n_out as *const u32 as *const c_void);
            enc.set_bytes(4, 4, &k_in as *const u32 as *const c_void);
            enc.dispatch_thread_groups(
                MTLSize::new(down_tgs, 1, 1),
                MTLSize::new(down_kh.threads_per_tg, 1, 1),
            );
        }
    }
}
