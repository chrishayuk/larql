//! Expert-block execution: prestaged, preselected, and the shared dispatch.
//!
//! Split out of `moe_dispatch.rs`; [`super`] composes the pieces.

#[allow(unused_imports)]
use super::*;
use crate::buffers::read_buffer_f32;
use crate::MetalBackend;
use larql_compute::{Activation, MoeGateRule, QuantFormat};
use metal::*;
use std::ffi::c_void;

impl MetalBackend {
    /// Pre-staged variant of `run_experts_preselected_metal`: takes per-expert
    /// `(gate_up_buf, down_buf)` Metal buffers (typically created once via
    /// `shared_buffer_no_copy` at server startup) instead of byte slices that
    /// would have to be memcpy'd into scratch on every call.
    ///
    /// Same wire output as `run_experts_preselected_metal` — only the staging
    /// path differs.  Because each expert's weights live in its own buffer we
    /// dispatch `q4k_ffn_gate_up` once per expert rather than once-for-all-K;
    /// the per-dispatch cost (~10–50µs on M3) is dwarfed by the eliminated
    /// memcpy (~1ms/layer at K=8).
    ///
    /// Serves Q4_K stores and plain gating only; anything else is refused.
    #[allow(clippy::too_many_arguments)]
    pub fn run_experts_prestaged_metal(
        &self,
        h_norm: &[f32],
        expert_bufs: &[(Buffer, Buffer)],
        expert_weights: &[f32],
        gate_rule: MoeGateRule,
        scratch: &MoeScratch,
    ) -> Result<Vec<f32>, ExpertBlockRefusal> {
        let hidden = h_norm.len();
        let inter = scratch.inter;
        let inter_padded = scratch.inter_padded;
        let activation = admit_gated(scratch.format, &PRESTAGED_EXPERT_FORMATS, gate_rule)?;
        debug_assert_eq!(hidden, scratch.hidden);
        debug_assert_eq!(expert_bufs.len(), expert_weights.len());

        if expert_bufs.is_empty() || hidden == 0 || inter == 0 {
            return Ok(vec![0.0f32; hidden]);
        }
        if expert_bufs.len() > scratch.top_k {
            return Err(ExpertBlockRefusal::TooManyExperts {
                capacity: scratch.top_k,
            });
        }
        scratch.check_prestaged(expert_bufs)?;

        let timing_enabled =
            larql_compute::options::env_flag(larql_compute::options::ENV_METAL_MOE_TIMING);
        let t_start = std::time::Instant::now();

        let valid_count = expert_bufs.len();

        // Stage h_norm only (small — `hidden * 4` bytes).
        unsafe {
            let x_ptr = scratch.x_buf.contents() as *mut f32;
            std::ptr::copy_nonoverlapping(h_norm.as_ptr(), x_ptr, hidden);
        }
        let t_stage = t_start.elapsed();

        let cmd = self.queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();

        // Per-expert gate+up dispatch.  Each expert's `gate_up_buf` holds
        // `[gate || up]`; the kernel takes them as separate buffers — pass
        // the same buffer twice with the up offset for the second binding.
        let row_bytes = scratch.row_bytes;
        let gate_half_bytes = (inter * row_bytes) as u64;
        let n_rows = inter as u32;
        let k_cols = scratch.weight_cols as u32;
        // Geometry travels with `q4k_ffn_gate_up_pipeline` — read it
        // off the `KernelHandle` rather than re-importing shader-module
        // constants, so a future bump of the field to a different
        // simdgroup variant doesn't silently drop rows. Same dispatch-
        // geometry-mismatch class as the q4_matvec_v4 ROADMAP entry.
        let gate_up_kh = &self.ffn.q4k_ffn_gate_up_pipeline;
        let tgs_per_mat = (inter as u64).div_ceil(gate_up_kh.rows_per_tg);

        for (e, (gate_up_buf, _)) in expert_bufs.iter().enumerate().take(valid_count) {
            enc.set_compute_pipeline_state(&gate_up_kh.state);
            // Wg = gate (offset 0), Wu = up (offset gate_half_bytes) within the
            // same per-expert mmap-backed buffer.
            enc.set_buffer(0, Some(gate_up_buf), 0);
            enc.set_buffer(1, Some(gate_up_buf), gate_half_bytes);
            enc.set_buffer(2, Some(&scratch.x_buf), 0);
            // Per-expert output offsets so K dispatches don't clobber each
            // other; same offsets the GELU/down dispatches read below.
            enc.set_buffer(3, Some(&scratch.g_out), (e * inter * 4) as u64);
            enc.set_buffer(4, Some(&scratch.u_out), (e * inter * 4) as u64);
            enc.set_bytes(5, 4, &n_rows as *const u32 as *const c_void);
            enc.set_bytes(6, 4, &k_cols as *const u32 as *const c_void);
            enc.dispatch_thread_groups(
                MTLSize::new(tgs_per_mat * 2, 1, 1),
                MTLSize::new(gate_up_kh.threads_per_tg, 1, 1),
            );
        }

        // Gated activation per expert (strided to inter_padded).
        let inter_u32 = inter as u32;
        for e in 0..valid_count {
            let g_offset = (e * inter * 4) as u64;
            let u_offset = (e * inter * 4) as u64;
            let a_offset = (e * inter_padded * 4) as u64;
            enc.set_compute_pipeline_state(self.gated_activation_pipeline(activation));
            enc.set_buffer(0, Some(&scratch.g_out), g_offset);
            enc.set_buffer(1, Some(&scratch.u_out), u_offset);
            enc.set_buffer(2, Some(&scratch.act_buf), a_offset);
            enc.set_bytes(3, 4, &inter_u32 as *const u32 as *const c_void);
            enc.dispatch_threads(
                MTLSize::new(inter as u64, 1, 1),
                MTLSize::new(
                    crate::kernels::DISPATCH_TG_MAX_THREADS.min(inter as u64),
                    1,
                    1,
                ),
            );
        }

        // Per-expert down projection — use each expert's pre-staged down buffer.
        let n_out = hidden as u32;
        let k_in = inter_padded as u32;
        // Pull dispatch geometry from the bound pipeline so this works for
        // both the 4sg and 8sg variants of `q4k_matvec` — hardcoding the
        // 4sg constants while dispatching the 8sg pipeline (the production
        // default since 2026-04-28) leaves simdgroups 4..7 unscheduled and
        // only writes rows 0..3 of each TG's 8-row range. See the matching
        // fix in `trait_impl/quant_matvec.rs::q4k_matvec`.
        let down_rows_per_tg = self.quant.q4k_matvec_pipeline.rows_per_tg;
        let down_threads_per_tg = self.quant.q4k_matvec_pipeline.threads_per_tg;
        let down_tgs = (hidden as u64).div_ceil(down_rows_per_tg);
        for (e, (_, down_buf)) in expert_bufs.iter().enumerate().take(valid_count) {
            let act_offset = (e * inter_padded * 4) as u64;
            let out_offset = (e * hidden * 4) as u64;
            enc.set_compute_pipeline_state(&self.quant.q4k_matvec_pipeline.state);
            enc.set_buffer(0, Some(down_buf), 0);
            enc.set_buffer(1, Some(&scratch.act_buf), act_offset);
            enc.set_buffer(2, Some(&scratch.expert_outs), out_offset);
            enc.set_bytes(3, 4, &n_out as *const u32 as *const c_void);
            enc.set_bytes(4, 4, &k_in as *const u32 as *const c_void);
            enc.dispatch_thread_groups(
                MTLSize::new(down_tgs, 1, 1),
                MTLSize::new(down_threads_per_tg, 1, 1),
            );
        }
        enc.end_encoding();
        cmd.commit();
        crate::cb_status::wait_or_abort(
            cmd,
            "crates/larql-compute-metal/src/moe_dispatch/experts.rs:140",
        );
        let t_gpu = t_start.elapsed();

        let all_expert_outputs = read_buffer_f32(&scratch.expert_outs, valid_count * hidden);
        let mut moe_out = vec![0.0f32; hidden];
        for e in 0..valid_count {
            let w = expert_weights[e];
            let out_slice = &all_expert_outputs[e * hidden..(e + 1) * hidden];
            for (acc, &v) in moe_out.iter_mut().zip(out_slice) {
                *acc += v * w;
            }
        }
        let t_total = t_start.elapsed();
        if timing_enabled {
            eprintln!(
                "[run_experts_metal/prestaged] K={valid_count} stage={:.2}ms gpu={:.2}ms \
                 readback+sum={:.2}ms total={:.2}ms",
                t_stage.as_secs_f32() * 1000.0,
                (t_gpu - t_stage).as_secs_f32() * 1000.0,
                (t_total - t_gpu).as_secs_f32() * 1000.0,
                t_total.as_secs_f32() * 1000.0,
            );
        }
        Ok(moe_out)
    }

    /// Run a pre-selected set of MoE experts on the GPU and return their
    /// weighted sum.  Public surface used by `larql-server`'s shard endpoint —
    /// the client picks experts via its router, the server only computes them.
    ///
    /// `h_norm` is the *already* `pre_experts_norm`-applied residual.
    /// `expert_ids` and `expert_weights` are paired (both length K).
    /// `gate_rule` is the layer's declared expert combine, and `scratch` must
    /// have been built for the layer's own weight format.
    /// `get_expert_bytes(eid)` returns `(gate_up_bytes, down_bytes)` mmap
    /// slices for one expert, or `None` if this shard does not hold it.
    ///
    /// An expert with a nonzero weight that is missing or truncated refuses
    /// the call: the client would add a partial sum as if it were whole.
    ///
    /// Returns the weighted sum **without** post-experts norm — the client
    /// applies post-norm once after summing across shards, since
    /// `rms_norm(a) + rms_norm(b) ≠ rms_norm(a + b)`.
    pub fn run_experts_preselected_metal<'w, F>(
        &self,
        h_norm: &[f32],
        expert_ids: &[usize],
        expert_weights: &[f32],
        gate_rule: MoeGateRule,
        scratch: &MoeScratch,
        get_expert_bytes: F,
    ) -> Result<Vec<f32>, ExpertBlockRefusal>
    where
        F: Fn(usize) -> Option<(&'w [u8], &'w [u8])>,
    {
        let hidden = h_norm.len();
        debug_assert_eq!(hidden, scratch.hidden, "h_norm hidden vs scratch.hidden");
        debug_assert!(
            expert_ids.len() == expert_weights.len(),
            "expert_ids and expert_weights must be same length"
        );
        admit_preselected_experts(scratch.format, gate_rule)?;

        let timing_enabled =
            larql_compute::options::env_flag(larql_compute::options::ENV_METAL_MOE_TIMING);
        let t_start = std::time::Instant::now();

        let staged = scratch.stage_experts(expert_ids, expert_weights, &get_expert_bytes)?;
        if staged.is_empty() || hidden == 0 || scratch.inter == 0 {
            return Ok(vec![0.0f32; hidden]);
        }

        // SAFETY: `x_buf` is a shared-storage buffer of `weight_cols >= hidden`
        // f32. Its tail past `hidden` stays zero.
        unsafe {
            let x_ptr = scratch.x_buf.contents() as *mut f32;
            std::ptr::copy_nonoverlapping(h_norm.as_ptr(), x_ptr, hidden);
        }
        let t_stage = t_start.elapsed();

        let cmd = self.queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        self.encode_staged_experts(enc, scratch, gate_rule, staged.len(), false);
        enc.end_encoding();
        cmd.commit();
        crate::cb_status::wait_or_abort(
            cmd,
            "crates/larql-compute-metal/src/moe_dispatch/experts.rs:349",
        );
        let t_gpu = t_start.elapsed();

        // CPU weighted sum (no post-experts norm — client does that across shards).
        let all_expert_outputs = read_buffer_f32(&scratch.expert_outs, staged.len() * hidden);
        let mut moe_out = vec![0.0f32; hidden];
        for (expert, out) in staged.iter().zip(all_expert_outputs.chunks_exact(hidden)) {
            for (acc, &v) in moe_out.iter_mut().zip(out) {
                *acc += v * expert.weight;
            }
        }
        let t_total = t_start.elapsed();
        if timing_enabled {
            eprintln!(
                "[run_experts_metal] K={} stage={:.2}ms gpu={:.2}ms readback+sum={:.2}ms total={:.2}ms",
                staged.len(),
                t_stage.as_secs_f32() * 1000.0,
                (t_gpu - t_stage).as_secs_f32() * 1000.0,
                (t_total - t_gpu).as_secs_f32() * 1000.0,
                t_total.as_secs_f32() * 1000.0,
            );
        }
        Ok(moe_out)
    }
}

/// Expert formats whose weights can be copied into scratch and run from it.
/// MXFP4 is absent: its scales are a second stream with no staging buffer.
pub(super) const STAGED_EXPERT_FORMATS: [QuantFormat; 3] =
    [QuantFormat::Q4_K, QuantFormat::Q4_KF, QuantFormat::Q6_K];

/// Expert formats [`MetalBackend::run_experts_prestaged_metal`] reads. Q4_KF
/// has Q4_K's block layout.
const PRESTAGED_EXPERT_FORMATS: [QuantFormat; 2] = [QuantFormat::Q4_K, QuantFormat::Q4_KF];

/// Whether [`MetalBackend::run_experts_preselected_metal`] can compute experts
/// stored as `format` and combined under `gate_rule`.
///
/// Callers ask before building a [`MoeScratch`], whose constructor panics on a
/// format no Metal expert kernel reads.
pub fn admit_preselected_experts(
    format: QuantFormat,
    gate_rule: MoeGateRule,
) -> Result<(), ExpertBlockRefusal> {
    crate::kernels::quant::admit_expert_format(format)
        .map_err(ExpertBlockRefusal::UnservedFormat)?;
    admit_gated(format, &STAGED_EXPERT_FORMATS, gate_rule).map(|_| ())
}

/// Admit a plain-gated layer in one of `served`, returning its activation.
///
/// These entry points take no bias vectors, so the rules that carry them are
/// refused along with the ones that have no kernel at all.
fn admit_gated(
    format: QuantFormat,
    served: &'static [QuantFormat],
    gate_rule: MoeGateRule,
) -> Result<Activation, ExpertBlockRefusal> {
    if !served.contains(&format) {
        return Err(ExpertBlockRefusal::FormatNotServedHere { format, served });
    }
    match gate_rule {
        MoeGateRule::Gated(
            activation @ (Activation::Silu | Activation::GeluTanh | Activation::GeluExact),
        ) => Ok(activation),
        other => Err(ExpertBlockRefusal::GateRuleNotServed(other)),
    }
}

#[cfg(test)]
mod tests;
