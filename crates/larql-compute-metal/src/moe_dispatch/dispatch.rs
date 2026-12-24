//! The GPU expert dispatch: route, stage, run, combine, against
//! pre-allocated scratch.
//!
//! Split out of `moe_dispatch.rs`; [`super`] composes the pieces.

#[allow(unused_imports)]
use super::*;
use crate::buffers::read_buffer_f32;
use crate::MetalBackend;
use larql_compute::cpu::ops::moe::{
    moe_expert_input, moe_post_expert_output, moe_route_from_router_input, moe_router_input,
};
use larql_compute::MoeLayerWeights;

impl MetalBackend {
    /// The supplier is a trait object rather than a generic parameter on
    /// purpose. It is invoked `top_k` times per MoE layer — ~96 indirect
    /// calls per token against milliseconds of GPU work — while a generic
    /// monomorphises this whole body once per distinct closure
    /// type at every call site, which bloats the binary and makes the
    /// file's measured coverage a function of how many closure types
    /// happen to exist rather than of what is tested.
    pub(crate) fn gpu_moe_dispatch_with_scratch<'w>(
        &self,
        h_post_attn: &[f32],
        moe: &MoeLayerWeights<'_>,
        eps: f32,
        scratch: &MoeScratch,
        get_expert_bytes: &dyn Fn(usize) -> Option<(&'w [u8], &'w [u8])>,
    ) -> Result<Vec<f32>, ExpertBlockRefusal> {
        let hidden = h_post_attn.len();
        let inter = moe.intermediate_size;
        let top_k = moe.top_k;
        // ClampedGlu (with its biases) has a dedicated activation kernel
        // below. What has NO kernel is a Gated layer with expert biases —
        // no current model ships that combination, and running it bias-less
        // would be a plausible-looking wrong forward. Refuse it loudly.
        assert!(
            matches!(moe.gate_rule, larql_compute::MoeGateRule::ClampedGlu { .. })
                || (moe.experts_gate_up_bias.is_empty() && moe.experts_down_bias.is_empty()),
            "Metal MoE dispatch has no biased-Gated expert kernel; this \
             layer's biased experts must run on the CPU path"
        );
        // Checked HERE, at the top of the body, because everything below
        // it — this dispatch and the zero-copy fast path it delegates to
        // — encodes. Both carry a backstop arm on the combine match; a
        // refusal that reached one of those would abort the process
        // rather than report itself.
        assert!(
            crate::kernels::ffn::expert_activation_supported(&moe.gate_rule),
            "{}",
            crate::kernels::ffn::CLAMPED_GATED_REFUSAL
        );
        debug_assert_eq!(
            moe.gate_up_cols(hidden),
            scratch.weight_cols,
            "MoE scratch was sized for a different gate/up row width"
        );
        debug_assert_eq!(moe.expert_data_format, scratch.format);
        debug_assert_eq!(top_k, scratch.top_k, "MoE top_k drift across layers");
        debug_assert_eq!(
            inter, scratch.inter,
            "MoE intermediate_size drift across layers"
        );
        debug_assert_eq!(
            hidden, scratch.hidden,
            "MoE hidden_size drift across layers"
        );

        // ── 1. CPU expert input + router ─────────────────────────────────
        // The policy comes from `MoeLayerWeights`, so Gemma's
        // pre_experts_norm routing convention is no longer implicit here.
        let expert_input = moe_expert_input(h_post_attn, moe, 0.0, eps);
        let router_in = moe_router_input(h_post_attn, &expert_input, moe, 0.0, eps);
        let (expert_indices, expert_weights) = moe_route_from_router_input(&router_in, moe);

        // ── 1.5 Zero-copy fast path ──────────────────────────────────────
        // When every selected expert's byte slices resolve inside a
        // registered mmap region (`register_weight_region` at engine
        // setup), bind them as region offsets and skip the staging
        // memcpys entirely — they are ~2 GB/token of CPU bandwidth on
        // GPT-OSS-class models. Any miss (unregistered region, short
        // slice) falls through to the staged path below, which refuses a
        // missing or short expert.
        if let Some(resolved) =
            self.resolve_selected_experts(scratch, moe, &expert_indices, &expert_weights, |ei| {
                get_expert_bytes(ei)
            })
        {
            return Ok(self.dispatch_experts_zero_copy(
                &expert_input,
                moe,
                eps,
                scratch,
                &resolved,
            ));
        }

        // The staged path's kernels, named before anything is staged or
        // encoded. `MoeScratch` admission already refused formats with no
        // expert kernel at all; MXFP4 has one, but only through the
        // zero-copy route (a split-scale bank has no staging buffer for its
        // second stream). Refusing it here, rather than at the down-kernel
        // binding assert, keeps the refusal ahead of the live encoder.
        assert!(
            STAGED_EXPERT_FORMATS.contains(&scratch.format),
            "moe_dispatch: the staged expert path serves Q4_K, Q4_KF and Q6_K; \
             {:?} experts must resolve through the zero-copy route",
            scratch.format,
        );

        // ── 2. Stage expert weight bytes into pre-allocated Metal buffers ─
        let staged = scratch.stage_experts(&expert_indices, &expert_weights, get_expert_bytes)?;
        if staged.is_empty() {
            // Every routed expert had weight zero.
            return Ok(vec![0.0f32; hidden]);
        }

        // De-interleave each expert's fused gate/up bias row into the staging
        // buffers at the slot its weights landed in, so the activation kernel
        // reads slot-aligned bias vectors. The interleave convention is owned
        // by `ExpertMlp::{gate,up}_bias` (FusedHalf), not re-derived here.
        let stage_biases = !moe.experts_gate_up_bias.is_empty();
        if stage_biases {
            for (slot, expert) in staged.iter().enumerate() {
                let mlp = moe.expert_mlp(expert.expert);
                // SAFETY: shared-storage buffers of `top_k * inter` f32, and
                // `stage_experts` returns at most `top_k` slots.
                unsafe {
                    let gb = (scratch.gate_bias_buf.contents() as *mut f32).add(slot * inter);
                    let ub = (scratch.up_bias_buf.contents() as *mut f32).add(slot * inter);
                    for j in 0..inter {
                        *gb.add(j) = mlp.gate_bias(j);
                        *ub.add(j) = mlp.up_bias(j);
                    }
                }
            }
        }

        // ── 3. Stage router-normed input into pre-allocated x_buf ─────────
        // The buffer is `weight_cols` wide with a permanently-zero tail, so
        // the writer's row padding contributes nothing to any dot product.
        unsafe {
            let x_ptr = scratch.x_buf.contents() as *mut f32;
            std::ptr::copy_nonoverlapping(expert_input.as_ptr(), x_ptr, hidden);
        }

        let cmd = self.queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();

        // ── 4. Gate/up, combine and down ─────────────────────────────────
        self.encode_staged_experts(enc, scratch, moe.gate_rule, staged.len(), stage_biases);
        enc.end_encoding();
        cmd.commit();
        crate::cb_status::wait_or_abort(
            cmd,
            "crates/larql-compute-metal/src/moe_dispatch/dispatch.rs:330",
        );

        // ── 5. CPU weighted sum + post-experts norm ──────────────────────
        // The down bias joins each expert's output BEFORE the routing
        // weight, matching the reference (`ExpertWeightFfn::run_expert`
        // adds it inside the expert, then the caller weights). Applied here
        // on readback rather than in a shader: it is `hidden` adds per
        // expert against ~22 MB of weight reads.
        let all_expert_outputs = read_buffer_f32(&scratch.expert_outs, staged.len() * hidden);
        let mut moe_out = vec![0.0f32; hidden];
        for (e, expert) in staged.iter().enumerate() {
            let w = expert.weight;
            let mlp = moe.expert_mlp(expert.expert);
            let out_slice = &all_expert_outputs[e * hidden..(e + 1) * hidden];
            if mlp.down_bias.is_empty() {
                for (acc, &v) in moe_out.iter_mut().zip(out_slice) {
                    *acc += v * w;
                }
            } else {
                for ((acc, &v), &b) in moe_out.iter_mut().zip(out_slice).zip(mlp.down_bias) {
                    *acc += (v + b) * w;
                }
            }
        }

        Ok(moe_post_expert_output(&moe_out, moe, 0.0, eps))
    }
}

#[cfg(test)]
mod tests;
