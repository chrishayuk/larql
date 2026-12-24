//! Norms, scales, residual adds and the linear dispatch helper.

use crate::MetalBackend;
use metal::{Buffer, ComputeCommandEncoderRef};

#[allow(unused_imports)]
use super::*;

/// How one policy turns a head: the leading `rotary_dim` coordinates
/// rotate as one rotate-half block and the rest pass through, with
/// `cos`/`sin` scaled by `amplitude`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rotation {
    pub rotary_dim: usize,
    pub amplitude: f32,
}

impl MetalBackend {
    /// Encode weightless per-head RMS over `x` **in place**, one
    /// threadgroup per head.
    ///
    /// In place because the interpreter's `qk_norm_in_place` is, and a
    /// lowering that quietly introduced a copy would diverge the moment
    /// a caller relied on aliasing.
    pub fn encode_parameter_free_qk_norm(
        &self,
        enc: &ComputeCommandEncoderRef,
        x: &Buffer,
        x_offset: u64,
        num_heads: usize,
        head_dim: usize,
        eps: f32,
    ) {
        let pipeline = &self.norms.qk_norm_parameter_free_pipeline;
        enc.set_compute_pipeline_state(pipeline);
        enc.set_buffer(0, Some(x), x_offset);
        set_u32(enc, 1, head_dim as u32);
        set_f32(enc, 2, eps);
        // One threadgroup per head; threads cooperate over `head_dim`.
        // Capped at the pipeline's own limit, and at 1024 so the
        // shader's 32-slot simdgroup-partial array cannot overflow.
        let threads = (head_dim as u64)
            .next_power_of_two()
            .clamp(32, pipeline.max_total_threads_per_threadgroup().min(1024));
        enc.dispatch_thread_groups(
            metal::MTLSize::new(num_heads as u64, 1, 1),
            metal::MTLSize::new(threads, 1, 1),
        );
    }

    /// Encode a WEIGHTED per-head RMS norm in place — Gemma's `q_norm` /
    /// `k_norm` (`[head_dim]` weight, `1 + w` when `weight_offset` is 1),
    /// through the served `qk_norm` kernel, one threadgroup per head.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_weighted_qk_norm(
        &self,
        enc: &ComputeCommandEncoderRef,
        x: &Buffer,
        x_offset: u64,
        weight: &Buffer,
        num_heads: usize,
        head_dim: usize,
        eps: f32,
        weight_offset: f32,
    ) {
        let pipeline = &self.norms.qk_norm_pipeline;
        enc.set_compute_pipeline_state(pipeline);
        enc.set_buffer(0, Some(x), x_offset);
        enc.set_buffer(1, Some(x), x_offset);
        enc.set_buffer(2, Some(weight), 0);
        set_u32(enc, 3, head_dim as u32);
        set_u32(enc, 4, num_heads as u32);
        set_f32(enc, 5, eps);
        set_f32(enc, 6, weight_offset);
        // The served stage's geometry: one threadgroup per head, threads a
        // power of two up to 512 covering `head_dim`.
        let threads = (head_dim as u64)
            .next_power_of_two()
            .clamp(1, crate::stages::qk_norm::MAX_TG_WIDTH);
        enc.dispatch_thread_groups(
            metal::MTLSize::new(num_heads as u64, 1, 1),
            metal::MTLSize::new(threads, 1, 1),
        );
    }

    /// Encode `out = a * sigmoid(g)` — the judged attention output gate.
    pub fn encode_sigmoid_gate(
        &self,
        enc: &ComputeCommandEncoderRef,
        a: &Buffer,
        g: &Buffer,
        out: &Buffer,
        len: usize,
    ) {
        let pipeline = &self.norms.sigmoid_gate_multiply_pipeline;
        enc.set_compute_pipeline_state(pipeline);
        enc.set_buffer(0, Some(a), 0);
        enc.set_buffer(1, Some(g), 0);
        enc.set_buffer(2, Some(out), 0);
        set_u32(enc, 3, len as u32);
        let tg = pipeline
            .max_total_threads_per_threadgroup()
            .clamp(1, crate::kernels::DISPATCH_TG_MAX_THREADS);
        enc.dispatch_thread_groups(
            metal::MTLSize::new((len as u64).div_ceil(tg), 1, 1),
            metal::MTLSize::new(tg, 1, 1),
        );
    }
}

impl MetalBackend {
    /// Encode `x *= scalar` over `len` floats, in place.
    pub fn encode_scale_vector(
        &self,
        enc: &ComputeCommandEncoderRef,
        x: &Buffer,
        len: usize,
        scalar: f32,
    ) {
        let pipeline = &self.norms.scale_vector_pipeline;
        enc.set_compute_pipeline_state(pipeline);
        enc.set_buffer(0, Some(x), 0);
        enc.set_buffer(1, Some(x), 0);
        set_u32(enc, 2, len as u32);
        set_f32(enc, 3, scalar);
        dispatch_linear(enc, pipeline, len);
    }

    /// Encode RoPE over `num_heads` heads at `position`, in place.
    ///
    /// `inv_freq` is host-computed (`theta^(-2i/rotary_dim)` for a plain
    /// rotary) to match the interpreter's `rope_rotate`; both use the
    /// half-split convention over the rotated block (`x[i]`,
    /// `x[i + rotary_dim/2]` are the real/imaginary pair), which is the
    /// detail an interleaved-convention kernel would get silently wrong.
    ///
    /// One position is a one-row [`Self::encode_rope_rows`]: decode and a
    /// VERIFY-N block must rotate through the SAME kernel. `rope_rows` and
    /// `rope_at_pos_batched` share their arithmetic in source, but under
    /// fast math the compiler may lower a uniform `pos` and a per-thread
    /// `pos` differently — the macos-14 runner's GPU does, and the two
    /// disagreed in the last bits. One kernel makes verify == greedy a
    /// property of the code, not of the GPU's compiler.
    ///
    /// The cos/sin amplitude — 1.0 for plain rope, YaRN's
    /// `attention_amplitude` for a scaled layer — comes from the plan's
    /// position policy, never invented here (A-9.4).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_rope(
        &self,
        enc: &ComputeCommandEncoderRef,
        x: &Buffer,
        x_offset: u64,
        num_heads: usize,
        head_dim: usize,
        inv_freq: &Buffer,
        position: usize,
        rotation: Rotation,
    ) {
        self.encode_rope_rows(
            enc, x, x_offset, num_heads, head_dim, inv_freq, position, rotation, 1,
        );
    }

    /// Encode `x[off..][i] += bias[i]` over `len` elements — a projection
    /// bias joining its output in place (the same `bias_add` kernel the
    /// decode path uses).
    pub fn encode_bias_add(
        &self,
        enc: &ComputeCommandEncoderRef,
        x: &Buffer,
        x_offset: u64,
        bias: &Buffer,
        len: usize,
    ) {
        crate::stages::bias_add::encode(
            enc,
            &self.attention.bias_add_pipeline,
            x,
            x_offset,
            bias,
            len,
        );
    }

    /// Encode `x[i] += table[row][i]` over a `[rows, len]` table — one
    /// row of a learned input position table joining the embedded token.
    pub fn encode_table_row_add(
        &self,
        enc: &ComputeCommandEncoderRef,
        x: &Buffer,
        table: &Buffer,
        row: usize,
        len: usize,
    ) {
        enc.set_compute_pipeline_state(&self.attention.bias_add_pipeline);
        enc.set_buffer(0, Some(x), 0);
        enc.set_buffer(
            1,
            Some(table),
            (row * len * std::mem::size_of::<f32>()) as u64,
        );
        set_u32(enc, 2, len as u32);
        dispatch_linear(enc, &self.attention.bias_add_pipeline, len);
    }

    /// Encode `out = a + b_scale * b`.
    pub fn encode_residual_add(
        &self,
        enc: &ComputeCommandEncoderRef,
        a: &Buffer,
        b: &Buffer,
        out: &Buffer,
        len: usize,
        b_scale: f32,
    ) {
        let pipeline = &self.norms.residual_add_pipeline;
        enc.set_compute_pipeline_state(pipeline);
        enc.set_buffer(0, Some(a), 0);
        enc.set_buffer(1, Some(b), 0);
        enc.set_buffer(2, Some(out), 0);
        set_u32(enc, 3, len as u32);
        set_f32(enc, 4, b_scale);
        dispatch_linear(enc, pipeline, len);
    }
}

/// One thread per element, threadgroups sized from the pipeline's own
/// limit rather than a shader constant.
///
/// Public so an out-of-crate parity test can dispatch a bound kernel with
/// the SAME geometry production uses: a test that computed its own
/// threadgroup size would be checking a dispatch this crate never issues.
pub fn dispatch_linear(
    enc: &ComputeCommandEncoderRef,
    pipeline: &metal::ComputePipelineState,
    len: usize,
) {
    let tg = pipeline
        .max_total_threads_per_threadgroup()
        .clamp(1, crate::kernels::DISPATCH_TG_MAX_THREADS);
    enc.dispatch_thread_groups(
        metal::MTLSize::new((len as u64).div_ceil(tg), 1, 1),
        metal::MTLSize::new(tg, 1, 1),
    );
}

impl MetalBackend {
    /// Encode `h_out = h_in + residual_scale * branch` (`residual_scale` is
    /// 1.0 when the plan carries no residual-scale op), with the plan's
    /// post-norm, if any, on the branch before the add or on the sum after
    /// it.
    ///
    /// The order is load-bearing and the reason this is one function
    /// rather than two calls at each site: the two orders are different
    /// models, and "post-attention norm" is an ambiguous enough name that a
    /// lowering could plausibly do either. [`PostNormSite`] says which.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_branch_norm_then_residual(
        &self,
        enc: &ComputeCommandEncoderRef,
        h_in: &Buffer,
        branch: &Buffer,
        h_out: &Buffer,
        post: Option<&PostNorm<'_>>,
        hidden: usize,
        residual_scale: f32,
    ) {
        match post {
            None => self.encode_residual_add(enc, h_in, branch, h_out, hidden, residual_scale),
            Some(p) => match p.site {
                PostNormSite::Branch => {
                    self.encode_norm(enc, &p.norm, branch, p.scratch, hidden);
                    self.encode_residual_add(enc, h_in, p.scratch, h_out, hidden, residual_scale);
                }
                PostNormSite::Carrier => {
                    self.encode_residual_add(enc, h_in, branch, p.scratch, hidden, residual_scale);
                    self.encode_norm(enc, &p.norm, p.scratch, h_out, hidden);
                }
            },
        }
    }
}

impl MetalBackend {
    /// VERIFY-N: [`Self::encode_branch_norm_then_residual`] over `rows`
    /// positions — the post-norm a per-row reduction, one threadgroup per
    /// row, and ONE residual add over the whole block, which is
    /// elementwise. `post_scratch` (`[rows, hidden]`) stands in for the
    /// post-norm's single-position scratch.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_branch_norm_then_residual_rows(
        &self,
        enc: &ComputeCommandEncoderRef,
        h_in: &Buffer,
        branch: &Buffer,
        h_out: &Buffer,
        post: Option<&PostNorm<'_>>,
        post_scratch: &Buffer,
        hidden: usize,
        rows: usize,
        residual_scale: f32,
    ) {
        let add = |branch: &Buffer, out: &Buffer| {
            self.encode_residual_add(enc, h_in, branch, out, rows * hidden, residual_scale);
        };
        match post {
            None => add(branch, h_out),
            Some(p) => match p.site {
                PostNormSite::Branch => {
                    self.encode_norm_rows(enc, &p.norm, branch, post_scratch, hidden, rows);
                    add(post_scratch, h_out);
                }
                PostNormSite::Carrier => {
                    add(branch, post_scratch);
                    self.encode_norm_rows(enc, &p.norm, post_scratch, h_out, hidden, rows);
                }
            },
        }
    }
}

impl MetalBackend {
    /// VERIFY-N: RMS norm of `rows` vectors of `len` floats, `[rows, len]`
    /// from `x_offset` into `out` from `out_offset`, in ONE dispatch — one
    /// threadgroup per row at `input_norm::encode_f32`'s width, so each row
    /// is bit-identical to that single-row dispatch.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_rms_norm_rows(
        &self,
        enc: &ComputeCommandEncoderRef,
        x: &Buffer,
        x_offset: u64,
        weight: &Buffer,
        out: &Buffer,
        out_offset: u64,
        len: usize,
        rows: usize,
        eps: f32,
        weight_offset: f32,
    ) {
        let pipeline = &self.norms.rms_norm_rows_pipeline;
        enc.set_compute_pipeline_state(pipeline);
        enc.set_buffer(0, Some(x), x_offset);
        enc.set_buffer(1, Some(weight), 0);
        enc.set_buffer(2, Some(out), out_offset);
        set_u32(enc, 3, len as u32);
        set_f32(enc, 4, eps);
        set_f32(enc, 5, weight_offset);
        enc.dispatch_thread_groups(
            metal::MTLSize::new(rows as u64, 1, 1),
            metal::MTLSize::new(
                crate::kernels::DISPATCH_TG_MAX_THREADS.min(len as u64),
                1,
                1,
            ),
        );
    }

    /// VERIFY-N: [`Self::encode_rope`] over `rows` consecutive positions
    /// from `position` (`[rows, num_heads, head_dim]` from `x_offset`), in
    /// one dispatch.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_rope_rows(
        &self,
        enc: &ComputeCommandEncoderRef,
        x: &Buffer,
        x_offset: u64,
        num_heads: usize,
        head_dim: usize,
        inv_freq: &Buffer,
        position: usize,
        rotation: Rotation,
        rows: usize,
    ) {
        let Rotation {
            rotary_dim,
            amplitude,
        } = rotation;
        let pipeline = &self.attention.rope_rows_pipeline;
        enc.set_compute_pipeline_state(pipeline);
        enc.set_buffer(0, Some(x), x_offset);
        set_u32(enc, 1, head_dim as u32);
        enc.set_buffer(2, Some(inv_freq), 0);
        set_u32(enc, 3, position as u32);
        set_u32(enc, 4, rotary_dim as u32);
        set_u32(enc, 5, num_heads as u32);
        set_f32(enc, 6, amplitude);
        set_u32(enc, 7, (rows * num_heads) as u32);
        enc.dispatch_thread_groups(
            metal::MTLSize::new((rotary_dim / 2) as u64, (rows * num_heads) as u64, 1),
            metal::MTLSize::new(1, 1, 1),
        );
    }
}
