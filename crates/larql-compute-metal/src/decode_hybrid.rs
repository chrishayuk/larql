//! Hybrid decode — GPU attention only, returns hidden state for CPU FFN.
//!
//! Unlike `decode_token` which runs attention+FFN on GPU in one command buffer,
//! this runs ONLY the attention portion per layer:
//!   norm → QKV → RoPE → V-norm → KV cache → attend → O proj → residual+norm
//!
//! The caller then runs FFN on CPU (e.g., vindex walk) and feeds the result
//! back for the next layer.
//!
//! This enables the hybrid pipeline: GPU attention + vindex walk FFN,
//! replacing 13.6ms of GPU FFN with ~1ms/layer of mmap'd sparse accumulation.

use metal::MTLSize;

use crate::ops;
use crate::MetalBackend;
use larql_models::quant::ggml::LEGACY_BLOCK_ELEMS;

impl MetalBackend {
    /// Run ONE layer of attention on GPU with KV cache, return post-attention hidden state.
    ///
    /// Steps: input norm → QKV projection → RoPE → V-norm → KV append → KV attend →
    /// O projection → post-attention residual + post-attn norm.
    ///
    /// Does NOT run FFN — caller handles that (typically via vindex walk).
    /// Returns the post-attention, pre-FFN-norm hidden state as f32 vector.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_attention_layer(
        &self,
        kv_cache: &mut ops::kv_cache::KVCache,
        layer: &larql_compute::FullPipelineLayer,
        layer_idx: usize,
        x: &[f32],
        hidden: usize,
        q_dim: usize,
        kv_dim: usize,
    ) -> Vec<f32> {
        let hidden_val = hidden as u32;
        let norm_offset = layer.norm_offset;
        let eps = layer.eps;
        let scale = layer.attn_scale;
        let layer_head_dim = layer.head_dim;
        let layer_num_q_heads = layer.num_q_heads;
        let layer_num_kv_heads = layer.num_kv_heads;
        let layer_rope_plan = &layer.rope_freq;
        let layer_rotary_dim = if layer.rotary_dim > 0 {
            layer.rotary_dim
        } else {
            layer_head_dim
        };
        // Operand-local ABI selection. A single `uses_kquant` boolean read
        // from `wq` used to route QKV, the O projection and their scale
        // bindings alike — so one operand's representation decided how a
        // different operand was interpreted. Q4_0 fell to the Q8 branches
        // and had its 18-byte packed blocks handed to `q8_qkv_proj` /
        // `q8_matvec` as though they were int8 rows, which only survived
        // because callers fabricated an empty scale buffer.
        //
        // Q4_0 attention is not supported by any route here: the Q8
        // kernels need int8 weights plus external scales, and Q4_0 has
        // neither. Production cannot construct it either —
        // `attn_str_to_format` admits only Q4_K and Q6_K. Refuse loudly
        // rather than reinterpret the bytes.
        assert_ne!(
            layer.wq.format(),
            larql_compute::QuantFormat::Q4_0,
            "Q4_0 attention weights are not supported: the k-quant route does not \
             handle Q4_0 QKV and the Q8 route needs external scales Q4_0 has no \
             source for"
        );
        assert_ne!(
            layer.wo.format(),
            larql_compute::QuantFormat::Q4_0,
            "Q4_0 O-projection weights are not supported on the hybrid path"
        );
        // The O-projection kernel, chosen from `wo`'s own format and
        // resolved HERE, before any command encoder exists. This used to be
        // `wo.format().is_kquant_family()` plus an if/else whose last arm
        // was `q4k_matvec`. But `is_kquant_family()` answers a layout
        // question, not a capability one: it is true for Q5_K, which has no
        // Metal kernel, so a Q5_K `wo` was read at Q4_K's 144-byte
        // super-block stride against its own 176. That is silent corruption
        // of every O projection, and anything else non-k-quant fell to the
        // Q8_0 route's external-scale shader. `None` = the Q8_0 legacy route.
        let o_kquant_pipeline = match layer.wo.format() {
            larql_compute::QuantFormat::Q4_K => Some(&self.quant.q4k_matvec_pipeline),
            larql_compute::QuantFormat::Q4_KF => Some(&self.attention.q4kf_proj_pipeline),
            larql_compute::QuantFormat::Q6_K => Some(&self.quant.q6k_matvec_pipeline),
            larql_compute::QuantFormat::Q8_0 => None,
            other => panic!(
                "hybrid O-projection has no Metal kernel for {other:?} wo weights; \
                 supported: Q4_K, Q4_KF, Q6_K, Q8_0"
            ),
        };
        // The QKV plan from the full (wq, wk, wv) triple — the same
        // authority decode and prefill consult. Selecting on `wq` alone
        // sent the production Gemma 3/4 shape (Q4_K Q/K + Q6_K V) to
        // the uniform Q4_K kernel, which strides V at 144 bytes per
        // superblock against Q6_K's 210-byte blocks — silent corruption
        // of every V projection (audit F2; same operand-local-ABI
        // lesson as the Phase A O-projection fix). Resolved HERE,
        // before any command encoder exists: a refusal panic must not
        // unwind past a live encoder, or Metal's "released without
        // endEncoding" assertion turns it into a process-killing
        // SIGTRAP.
        use crate::stages::qkv_proj::{plan_qkv, QkvFormatRoute, QkvInputEncoding};
        let qkv_plan = plan_qkv(layer.wq.format(), layer.wk.format(), layer.wv.format());
        let qkv_uses_f32_input = qkv_plan.input == QkvInputEncoding::F32;
        let qkv_kquant_pipeline = if qkv_uses_f32_input {
            Some(match qkv_plan.route {
                QkvFormatRoute::UniformQ4K => &self.attention.q4k_qkv_proj_pipeline,
                QkvFormatRoute::UniformQ4Kf => &self.attention.q4kf_qkv_proj_pipeline,
                QkvFormatRoute::MixedQ4kQ6kV => &self.attention.q4k_q6k_qkv_proj_pipeline,
                // Q8 input encoding takes the else-branch below.
                QkvFormatRoute::FusedQ8 => {
                    unreachable!("FusedQ8 carries the Q8 input encoding")
                }
                // The hybrid path has no per-projection escape, and
                // dispatching a fused kernel on a triple it does not
                // decode reinterprets weight bytes. Refuse loudly.
                QkvFormatRoute::PerProjection => panic!(
                    "hybrid QKV has no fused kernel for (wq={:?}, wk={:?}, wv={:?}); \
                     supported triples: Q4_K^3, Q4_KF^3, (Q4_K, Q4_K, Q6_K)",
                    layer.wq.format(),
                    layer.wk.format(),
                    layer.wv.format(),
                ),
            })
        } else {
            None
        };
        let layer_q_dim = layer_num_q_heads * layer_head_dim;
        let window_size = layer.sliding_window as u32;

        // Pre-cache weight buffers for this layer
        let wq_buf = self.bufs.get_bytes(layer.wq.data);
        let wk_buf = self.bufs.get_bytes(layer.wk.data);
        let wv_buf = self.bufs.get_bytes(layer.wv.data);
        let wo_buf = self.bufs.get_bytes(layer.wo.data);
        let wq_scale_buf = layer
            .wq
            .external_scales()
            .map(|s| self.bufs.transient_from_f32(s));
        let wk_scale_buf = layer
            .wk
            .external_scales()
            .map(|s| self.bufs.transient_from_f32(s));
        let wv_scale_buf = layer
            .wv
            .external_scales()
            .map(|s| self.bufs.transient_from_f32(s));
        let wo_scale_buf = layer
            .wo
            .external_scales()
            .map(|s| self.bufs.transient_from_f32(s));
        let input_norm_buf = self.bufs.transient_from_f32(layer.input_norm);
        let post_attn_norm_buf = self.bufs.transient_from_f32(layer.post_attn_norm);

        let h_buf = self.bufs.transient_from_f32(x);

        let cmd = self.queue.new_command_buffer();

        // ═══════════════════════════════════════════════════════════
        // ENCODER A: Input norm → QKV projection → RoPE → V-norm
        // ═══════════════════════════════════════════════════════════
        let q_out = self.bufs.output((q_dim * 4) as u64);
        let k_out = self.bufs.output((kv_dim * 4) as u64);
        let v_out = self.bufs.output((kv_dim * 4) as u64);

        let enc_a = cmd.new_compute_command_encoder();

        if qkv_uses_f32_input {
            use crate::ops::full_pipeline::encode_rms_norm;
            let norm_f32_buf = self.bufs.output((hidden * 4) as u64);
            let total_rows = (q_dim + kv_dim + kv_dim) as u32;
            let q_rows_val = q_dim as u32;
            let k_rows_val = kv_dim as u32;
            let v_rows_val = kv_dim as u32;
            let k_val = hidden as u32;

            encode_rms_norm(
                enc_a,
                &self.norms.rms_norm_pipeline,
                &h_buf,
                &input_norm_buf,
                &norm_f32_buf,
                hidden,
                eps,
                norm_offset,
            );

            // Pull dispatch geometry from the chosen `KernelHandle`,
            // not from a fixed shader-module constant. Q4_K and Q4_KF
            // have different `(ROWS_PER_TG, THREADS_PER_TG)` (8/256
            // vs 4/64) — using one shader's constants while binding
            // the other's pipeline silently drops 75 % of QKV rows.
            // Same dispatch-geometry-mismatch class as the q4_matvec_v4
            // ROADMAP ship-log entry. Route selection happened before
            // the encoder was created (see `qkv_kquant_pipeline`).
            let qkv_pipeline =
                qkv_kquant_pipeline.expect("kquant QKV branch implies a routed fused pipeline");
            let num_tgs = (total_rows as u64).div_ceil(qkv_pipeline.rows_per_tg);
            enc_a.set_compute_pipeline_state(&qkv_pipeline.state);
            enc_a.set_buffer(0, Some(&wq_buf), 0);
            enc_a.set_buffer(1, Some(&wk_buf), 0);
            enc_a.set_buffer(2, Some(&wv_buf), 0);
            enc_a.set_buffer(3, Some(&norm_f32_buf), 0);
            enc_a.set_buffer(4, Some(&q_out), 0);
            enc_a.set_buffer(5, Some(&k_out), 0);
            enc_a.set_buffer(6, Some(&v_out), 0);
            enc_a.set_bytes(7, 4, &q_rows_val as *const u32 as *const std::ffi::c_void);
            enc_a.set_bytes(8, 4, &k_rows_val as *const u32 as *const std::ffi::c_void);
            enc_a.set_bytes(9, 4, &v_rows_val as *const u32 as *const std::ffi::c_void);
            enc_a.set_bytes(10, 4, &k_val as *const u32 as *const std::ffi::c_void);
            enc_a.dispatch_thread_groups(
                MTLSize::new(num_tgs, 1, 1),
                MTLSize::new(qkv_pipeline.threads_per_tg, 1, 1),
            );
        } else {
            // Q8 path
            let q8_buf = self.bufs.output(hidden as u64);
            let q8s_buf = self
                .bufs
                .output((hidden.div_ceil(LEGACY_BLOCK_ELEMS) * 4) as u64);

            enc_a.set_compute_pipeline_state(&self.norms.rms_norm_q8_pipeline);
            enc_a.set_buffer(0, Some(&h_buf), 0);
            enc_a.set_buffer(1, Some(&input_norm_buf), 0);
            enc_a.set_buffer(2, Some(&q8_buf), 0);
            enc_a.set_buffer(3, Some(&q8s_buf), 0);
            enc_a.set_bytes(4, 4, &hidden_val as *const u32 as *const std::ffi::c_void);
            enc_a.set_bytes(5, 4, &eps as *const f32 as *const std::ffi::c_void);
            enc_a.set_bytes(6, 4, &norm_offset as *const f32 as *const std::ffi::c_void);
            enc_a.dispatch_threads(
                MTLSize::new(hidden as u64, 1, 1),
                MTLSize::new(
                    crate::kernels::DISPATCH_TG_MAX_THREADS.min(hidden as u64),
                    1,
                    1,
                ),
            );

            let total_rows = (q_dim + kv_dim + kv_dim) as u32;
            assert!(
                hidden <= crate::shaders::q8_attn_proj::MAX_K,
                "q8_qkv_proj stages its input in threadgroup memory capped at K = {}; \
                 hidden {hidden} would corrupt it (audit F13)",
                crate::shaders::q8_attn_proj::MAX_K,
            );
            enc_a.set_compute_pipeline_state(&self.attention.q8_qkv_proj_pipeline.state);
            enc_a.set_buffer(0, Some(&wq_buf), 0);
            enc_a.set_buffer(1, Some(&wk_buf), 0);
            enc_a.set_buffer(2, Some(&wv_buf), 0);
            enc_a.set_buffer(3, Some(&q8_buf), 0);
            enc_a.set_buffer(
                4,
                Some(
                    wq_scale_buf
                        .as_ref()
                        .expect("legacy scale path requires an external-scale format"),
                ),
                0,
            );
            enc_a.set_buffer(
                5,
                Some(
                    wk_scale_buf
                        .as_ref()
                        .expect("legacy scale path requires an external-scale format"),
                ),
                0,
            );
            enc_a.set_buffer(
                6,
                Some(
                    wv_scale_buf
                        .as_ref()
                        .expect("legacy scale path requires an external-scale format"),
                ),
                0,
            );
            enc_a.set_buffer(7, Some(&q8s_buf), 0);
            enc_a.set_buffer(8, Some(&q_out), 0);
            enc_a.set_buffer(9, Some(&k_out), 0);
            enc_a.set_buffer(10, Some(&v_out), 0);
            enc_a.set_bytes(
                11,
                4,
                &(q_dim as u32) as *const u32 as *const std::ffi::c_void,
            );
            enc_a.set_bytes(
                12,
                4,
                &(kv_dim as u32) as *const u32 as *const std::ffi::c_void,
            );
            enc_a.set_bytes(
                13,
                4,
                &(kv_dim as u32) as *const u32 as *const std::ffi::c_void,
            );
            enc_a.set_bytes(
                14,
                4,
                &(hidden as u32) as *const u32 as *const std::ffi::c_void,
            );
            enc_a.dispatch_thread_groups(
                MTLSize::new(
                    (total_rows as u64).div_ceil(self.attention.q8_qkv_proj_pipeline.rows_per_tg),
                    1,
                    1,
                ),
                MTLSize::new(self.attention.q8_qkv_proj_pipeline.threads_per_tg, 1, 1),
            );
        }

        // RoPE
        {
            // ABSOLUTE stream position for RoPE — not occupancy, which a
            // sliding window reduces.
            let pos = kv_cache.layers[layer_idx].abs_position as u32;
            let hd = layer_head_dim as u32;
            let rdim = layer_rotary_dim as u32;
            let rope_pairs = (layer_rotary_dim / 2) as u64;

            for qh in 0..layer_num_q_heads {
                let offset = (qh * layer_head_dim * 4) as u64;
                enc_a.set_compute_pipeline_state(&self.attention.rope_at_pos_pipeline);
                enc_a.set_buffer(0, Some(&q_out), offset);
                enc_a.set_bytes(1, 4, &hd as *const u32 as *const std::ffi::c_void);
                enc_a.set_bytes(3, 4, &pos as *const u32 as *const std::ffi::c_void);
                enc_a.set_bytes(4, 4, &rdim as *const u32 as *const std::ffi::c_void);
                crate::stages::rope_freq::bind(
                    enc_a,
                    2,
                    5,
                    layer_rope_plan,
                    layer_head_dim,
                    layer.rotary_dim,
                );
                enc_a.dispatch_threads(
                    MTLSize::new(rope_pairs, 1, 1),
                    MTLSize::new(rope_pairs.min(256), 1, 1),
                );
            }
            for kvh in 0..layer_num_kv_heads {
                let offset = (kvh * layer_head_dim * 4) as u64;
                enc_a.set_compute_pipeline_state(&self.attention.rope_at_pos_pipeline);
                enc_a.set_buffer(0, Some(&k_out), offset);
                enc_a.set_bytes(1, 4, &hd as *const u32 as *const std::ffi::c_void);
                enc_a.set_bytes(3, 4, &pos as *const u32 as *const std::ffi::c_void);
                enc_a.set_bytes(4, 4, &rdim as *const u32 as *const std::ffi::c_void);
                crate::stages::rope_freq::bind(
                    enc_a,
                    2,
                    5,
                    layer_rope_plan,
                    layer_head_dim,
                    layer.rotary_dim,
                );
                enc_a.dispatch_threads(
                    MTLSize::new(rope_pairs, 1, 1),
                    MTLSize::new(rope_pairs.min(256), 1, 1),
                );
            }
        }

        // V-norm
        if layer.has_v_norm {
            for kvh in 0..layer_num_kv_heads {
                let offset = (kvh * layer_head_dim * 4) as u64;
                let hd_val = layer_head_dim as u32;
                enc_a.set_compute_pipeline_state(&self.norms.v_norm_pipeline);
                enc_a.set_buffer(0, Some(&v_out), offset);
                enc_a.set_buffer(1, Some(&v_out), offset);
                enc_a.set_bytes(2, 4, &hd_val as *const u32 as *const std::ffi::c_void);
                enc_a.set_bytes(3, 4, &eps as *const f32 as *const std::ffi::c_void);
                enc_a.dispatch_threads(
                    MTLSize::new(layer_head_dim as u64, 1, 1),
                    MTLSize::new((layer_head_dim as u64).min(256), 1, 1),
                );
            }
        }

        enc_a.end_encoding();

        // ═══════════════════════════════════════════════════════════
        // ENCODER B: KV cache append + attend
        // ═══════════════════════════════════════════════════════════
        let attn_out = self.bufs.output((layer_q_dim * 4) as u64);
        {
            let enc_b = cmd.new_compute_command_encoder();
            ops::kv_cache::encode_kv_append(
                enc_b,
                &kv_cache.layers[layer_idx],
                &self.attention.kv_append_pipeline,
                &k_out,
                &v_out,
            );
            ops::kv_cache::encode_kv_attend(
                enc_b,
                &kv_cache.layers[layer_idx],
                &self.attention.kv_attend_pipeline,
                Some(&self.attention.kv_attend_long_pipeline),
                &q_out,
                &attn_out,
                layer_num_q_heads,
                scale,
                window_size,
                layer.attn_sinks,
                layer.attn_softcap,
            );
            enc_b.end_encoding();
        }
        kv_cache.layers[layer_idx].advance_one();

        // ═══════════════════════════════════════════════════════════
        // ENCODER C: O projection → residual add (post-attention)
        // Returns h + O(attention_output) — ready for FFN.
        // ═══════════════════════════════════════════════════════════
        let h_post_attn = self.bufs.output((hidden * 4) as u64);

        let enc_c = cmd.new_compute_command_encoder();

        // O projection — dispatched on `wo`'s own format.
        if let Some(o_pipeline) = o_kquant_pipeline {
            let o_rows = hidden as u32;
            let o_k = layer_q_dim as u32;
            let o_out = self.bufs.output((hidden * 4) as u64);
            let num_tgs = (hidden as u64).div_ceil(o_pipeline.rows_per_tg);
            enc_c.set_compute_pipeline_state(&o_pipeline.state);
            enc_c.set_buffer(0, Some(&wo_buf), 0);
            enc_c.set_buffer(1, Some(&attn_out), 0);
            enc_c.set_buffer(2, Some(&o_out), 0);
            enc_c.set_bytes(3, 4, &o_rows as *const u32 as *const std::ffi::c_void);
            enc_c.set_bytes(4, 4, &o_k as *const u32 as *const std::ffi::c_void);
            enc_c.dispatch_thread_groups(
                MTLSize::new(num_tgs, 1, 1),
                MTLSize::new(o_pipeline.threads_per_tg, 1, 1),
            );

            // Residual add: h_post_attn = h + O_out
            if layer.has_post_norms {
                // Post-norm: norm(O) then add
                let normed_o = self.bufs.output((hidden * 4) as u64);
                use crate::ops::full_pipeline::encode_rms_norm;
                encode_rms_norm(
                    enc_c,
                    &self.norms.rms_norm_pipeline,
                    &o_out,
                    &post_attn_norm_buf,
                    &normed_o,
                    hidden,
                    eps,
                    norm_offset,
                );
                use crate::ops::full_pipeline::encode_residual_add;
                encode_residual_add(
                    enc_c,
                    &self.norms.residual_add_pipeline,
                    &h_buf,
                    &normed_o,
                    &h_post_attn,
                    hidden,
                    layer.residual_multiplier,
                );
            } else {
                // Standard: add O directly
                use crate::ops::full_pipeline::encode_residual_add;
                encode_residual_add(
                    enc_c,
                    &self.norms.residual_add_pipeline,
                    &h_buf,
                    &o_out,
                    &h_post_attn,
                    hidden,
                    layer.residual_multiplier,
                );
            }
        } else {
            // Q8 path: quantize attention → Q8 O proj → residual
            let o_q8 = self.bufs.output(layer_q_dim as u64);
            let o_q8s = self
                .bufs
                .output((layer_q_dim.div_ceil(LEGACY_BLOCK_ELEMS) * 4) as u64);
            let o_out = self.bufs.output((hidden * 4) as u64);

            let dim_val = layer_q_dim as u32;
            let blocks = layer_q_dim.div_ceil(LEGACY_BLOCK_ELEMS) as u32;
            enc_c.set_compute_pipeline_state(&self.quant.q8_quant_pipeline);
            enc_c.set_buffer(0, Some(&attn_out), 0);
            enc_c.set_buffer(1, Some(&o_q8), 0);
            enc_c.set_buffer(2, Some(&o_q8s), 0);
            enc_c.set_bytes(3, 4, &dim_val as *const u32 as *const std::ffi::c_void);
            enc_c.dispatch_threads(
                MTLSize::new(blocks as u64, 1, 1),
                MTLSize::new(
                    crate::kernels::DISPATCH_TG_MAX_THREADS.min(blocks as u64),
                    1,
                    1,
                ),
            );

            let o_rows = hidden as u32;
            let o_k = layer_q_dim as u32;
            assert!(
                layer_q_dim <= crate::shaders::q8_matvec::MAX_K,
                "q8_matvec stages its Q8 input in threadgroup memory capped at K = {}; \
                 layer_q_dim {layer_q_dim} would corrupt it (audit F13)",
                crate::shaders::q8_matvec::MAX_K,
            );
            enc_c.set_compute_pipeline_state(&self.quant.q8_matvec_pipeline.state);
            enc_c.set_buffer(0, Some(&wo_buf), 0);
            enc_c.set_buffer(1, Some(&o_q8), 0);
            enc_c.set_buffer(
                2,
                Some(
                    wo_scale_buf
                        .as_ref()
                        .expect("legacy scale path requires an external-scale format"),
                ),
                0,
            );
            enc_c.set_buffer(3, Some(&o_q8s), 0);
            enc_c.set_buffer(4, Some(&o_out), 0);
            enc_c.set_bytes(5, 4, &o_rows as *const u32 as *const std::ffi::c_void);
            enc_c.set_bytes(6, 4, &o_k as *const u32 as *const std::ffi::c_void);
            enc_c.dispatch_thread_groups(
                MTLSize::new((hidden as u64).div_ceil(8), 1, 1),
                MTLSize::new(256, 1, 1),
            );

            // Residual
            if layer.has_post_norms {
                let normed_o = self.bufs.output((hidden * 4) as u64);
                use crate::ops::full_pipeline::encode_rms_norm;
                encode_rms_norm(
                    enc_c,
                    &self.norms.rms_norm_pipeline,
                    &o_out,
                    &post_attn_norm_buf,
                    &normed_o,
                    hidden,
                    eps,
                    norm_offset,
                );
                use crate::ops::full_pipeline::encode_residual_add;
                encode_residual_add(
                    enc_c,
                    &self.norms.residual_add_pipeline,
                    &h_buf,
                    &normed_o,
                    &h_post_attn,
                    hidden,
                    layer.residual_multiplier,
                );
            } else {
                use crate::ops::full_pipeline::encode_residual_add;
                encode_residual_add(
                    enc_c,
                    &self.norms.residual_add_pipeline,
                    &h_buf,
                    &o_out,
                    &h_post_attn,
                    hidden,
                    layer.residual_multiplier,
                );
            }
        }

        enc_c.end_encoding();

        cmd.commit();
        crate::cb_status::wait_or_abort(cmd, "crates/larql-compute-metal/src/decode_hybrid.rs:562");

        super::buffers::read_buffer_f32(&h_post_attn, hidden)
    }
}
