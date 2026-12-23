//! f32 matmul operations via Metal compute shaders.
//!
//! Tiled sgemm (32×32) for large matmuls, falls back to CPU for small ones.
//! The FLOP threshold is set by calibration.

use metal::*;
use ndarray::{Array2, ArrayView2};
use std::ffi::c_void;

use super::buffers::BufferCache;

/// Dispatch parameters for f32 matmul.
///
/// # Operand lifetimes
///
/// `A` is an activation: its allocation is short-lived and its address is
/// reused with different contents, so it is copied into a fresh buffer on every
/// call and never enters the address-keyed [`BufferCache`]. `B` is a weight.
/// [`Self::matmul`] and [`Self::matmul_transb`] cache it by address when it is
/// contiguous, so a contiguous `B` must outlive the backend and never change
/// (the [`BufferCache::get_f32`] contract).
pub struct F32Ops {
    pub sgemm_pipeline: ComputePipelineState,
    pub transb_pipeline: ComputePipelineState,
}

impl F32Ops {
    /// C = A × B  (A: [m,k], B: [k,n], C: [m,n])
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_notrans(
        &self,
        queue: &CommandQueue,
        bufs: &BufferCache,
        a_data: &[f32],
        buf_b: &Buffer,
        m: usize,
        n: usize,
        k: usize,
    ) -> Vec<f32> {
        let buf_a = bufs.transient_from_f32(a_data);
        let buf_c = bufs.output((m * n * 4) as u64);

        let cmd = queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        Self::encode_static(&self.sgemm_pipeline, enc, &buf_a, buf_b, &buf_c, m, n, k);
        enc.end_encoding();
        cmd.commit();
        crate::cb_status::wait_or_abort(cmd, "crates/larql-compute-metal/src/f32_ops.rs:40");

        super::buffers::read_buffer_f32(&buf_c, m * n)
    }

    /// C = A × B^T  (A: [m,k], B: [n,k], C: [m,n])
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_transb(
        &self,
        queue: &CommandQueue,
        bufs: &BufferCache,
        a_data: &[f32],
        buf_b: &Buffer,
        m: usize,
        n: usize,
        k: usize,
    ) -> Vec<f32> {
        let buf_a = bufs.transient_from_f32(a_data);
        let buf_c = bufs.output((m * n * 4) as u64);

        let cmd = queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        Self::encode_static(&self.transb_pipeline, enc, &buf_a, buf_b, &buf_c, m, n, k);
        enc.end_encoding();
        cmd.commit();
        crate::cb_status::wait_or_abort(cmd, "crates/larql-compute-metal/src/f32_ops.rs:66");

        super::buffers::read_buffer_f32(&buf_c, m * n)
    }

    /// Encode one matmul dispatch into a command encoder.
    /// Public for use by pipeline builders (full-layer Metal pipeline).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_static(
        pipeline: &ComputePipelineState,
        encoder: &ComputeCommandEncoderRef,
        buf_a: &Buffer,
        buf_b: &Buffer,
        buf_c: &Buffer,
        m: usize,
        n: usize,
        k: usize,
    ) {
        let m_val = m as u32;
        let n_val = n as u32;
        let k_val = k as u32;
        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(buf_a), 0);
        encoder.set_buffer(1, Some(buf_b), 0);
        encoder.set_buffer(2, Some(buf_c), 0);
        encoder.set_bytes(3, 4, &m_val as *const u32 as *const c_void);
        encoder.set_bytes(4, 4, &n_val as *const u32 as *const c_void);
        encoder.set_bytes(5, 4, &k_val as *const u32 as *const c_void);

        let tg = MTLSize::new(32, 32, 1);
        let grid = MTLSize::new(n.div_ceil(32) as u64, m.div_ceil(32) as u64, 1);
        encoder.dispatch_thread_groups(grid, tg);
    }

    /// f32 matmul with automatic GPU/CPU routing.
    pub fn matmul(
        &self,
        queue: &CommandQueue,
        bufs: &BufferCache,
        a: ArrayView2<f32>,
        b: ArrayView2<f32>,
        flop_threshold: usize,
    ) -> Array2<f32> {
        let (m, k) = (a.shape()[0], a.shape()[1]);
        let n = b.shape()[1];
        if 2 * m * n * k < flop_threshold {
            return a.dot(&b);
        }

        let a = a.as_standard_layout();
        let a_data = a.as_slice().expect("standard layout is contiguous");
        let buf_b = weight_buffer(bufs, b);

        let c = self.dispatch_notrans(queue, bufs, a_data, &buf_b, m, n, k);
        Array2::from_shape_vec((m, n), c).unwrap()
    }

    /// f32 matmul_transb with automatic GPU/CPU routing.
    pub fn matmul_transb(
        &self,
        queue: &CommandQueue,
        bufs: &BufferCache,
        a: ArrayView2<f32>,
        b: ArrayView2<f32>,
        flop_threshold: usize,
    ) -> Array2<f32> {
        let (m, k) = (a.shape()[0], a.shape()[1]);
        let n = b.shape()[0];
        if 2 * m * n * k < flop_threshold {
            return a.dot(&b.t());
        }

        let a = a.as_standard_layout();
        let a_data = a.as_slice().expect("standard layout is contiguous");
        let buf_b = weight_buffer(bufs, b);

        let c = self.dispatch_transb(queue, bufs, a_data, &buf_b, m, n, k);
        Array2::from_shape_vec((m, n), c).unwrap()
    }
}

/// GPU buffer for the weight operand. Only the caller's own contiguous
/// allocation may be cached by address: a layout-converted copy dies when this
/// function returns, and the cache (or a no-copy buffer) would outlive it.
fn weight_buffer(bufs: &BufferCache, b: ArrayView2<f32>) -> Buffer {
    match b.as_slice() {
        Some(weights) => bufs.get_f32(weights),
        None => {
            let copy = b.as_standard_layout();
            bufs.transient_from_f32(copy.as_slice().expect("standard layout is contiguous"))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MetalBackend;

    fn backend() -> MetalBackend {
        MetalBackend::new().expect("Metal device available on test host")
    }

    /// `dispatch_notrans` direct dispatch: A·B with contiguous inputs.
    /// Exercises the encoder-and-dispatch path used by `matmul` when
    /// the FLOP threshold says GPU.
    #[test]
    fn dispatch_notrans_runs_to_completion() {
        let m = backend();
        let mr = 8usize;
        let nr = 16usize;
        let kr = 32usize;
        let a = vec![0.5f32; mr * kr];
        let b = vec![0.25f32; kr * nr];
        let buf_b = m.bufs.transient_from_f32(&b);
        let out = m
            .f32_ops
            .dispatch_notrans(&m.queue, &m.bufs, &a, &buf_b, mr, nr, kr);
        assert_eq!(out.len(), mr * nr);
        assert!(out.iter().all(|v| v.is_finite()));
    }

    /// `dispatch_transb` direct dispatch: A·Bᵀ.
    #[test]
    fn dispatch_transb_runs_to_completion() {
        let m = backend();
        let mr = 8usize;
        let nr = 16usize;
        let kr = 32usize;
        let a = vec![0.5f32; mr * kr];
        let b_t = vec![0.25f32; nr * kr];
        let buf_b = m.bufs.transient_from_f32(&b_t);
        let out = m
            .f32_ops
            .dispatch_transb(&m.queue, &m.bufs, &a, &buf_b, mr, nr, kr);
        assert_eq!(out.len(), mr * nr);
        assert!(out.iter().all(|v| v.is_finite()));
    }

    /// `matmul` GPU path: force threshold = 1 so any non-trivial shape
    /// dispatches GPU.  Covers lines 113-133 (the GPU branch).
    #[test]
    fn matmul_above_threshold_takes_gpu_path() {
        let m = backend();
        let a = Array2::<f32>::from_shape_vec((8, 16), vec![0.5f32; 128]).unwrap();
        let b = Array2::<f32>::from_shape_vec((16, 32), vec![0.25f32; 512]).unwrap();
        let out = m.f32_ops.matmul(&m.queue, &m.bufs, a.view(), b.view(), 1);
        assert_eq!(out.shape(), &[8, 32]);
        assert!(out.iter().all(|v| v.is_finite()));
    }

    /// `matmul_transb` GPU path: same shape pattern, transposed B.
    /// Covers lines 149-169.
    #[test]
    fn matmul_transb_above_threshold_takes_gpu_path() {
        let m = backend();
        let a = Array2::<f32>::from_shape_vec((8, 16), vec![0.5f32; 128]).unwrap();
        let b_t = Array2::<f32>::from_shape_vec((32, 16), vec![0.25f32; 512]).unwrap();
        let out = m
            .f32_ops
            .matmul_transb(&m.queue, &m.bufs, a.view(), b_t.view(), 1);
        assert_eq!(out.shape(), &[8, 32]);
        assert!(out.iter().all(|v| v.is_finite()));
    }

    /// `matmul` GPU path with non-contiguous inputs — covers the
    /// `a.as_slice() == None` materialise branch (lines 118-121).
    /// Built by transposing an Array2 to get a column-major view.
    #[test]
    fn matmul_gpu_path_handles_non_contiguous_inputs() {
        let m = backend();
        // Build a 16×8 standard-layout array, view it transposed (8×16
        // but non-contiguous) and feed it as A.
        let a_data: Vec<f32> = (0..16 * 8).map(|i| (i as f32) * 0.001).collect();
        let a_owned = Array2::from_shape_vec((16, 8), a_data).unwrap();
        let a_view = a_owned.t(); // (8, 16) non-contiguous
        assert!(a_view.as_slice().is_none(), "view must be non-contiguous");
        let b = Array2::<f32>::from_shape_vec((16, 4), vec![0.25f32; 64]).unwrap();
        // B also non-contiguous by transposing a (4, 16) array.
        let b_t_owned =
            Array2::from_shape_vec((4, 16), (0..64).map(|i| i as f32 * 0.01).collect()).unwrap();
        let b_view = b_t_owned.t();
        assert!(b_view.as_slice().is_none());
        let out = m.f32_ops.matmul(&m.queue, &m.bufs, a_view, b_view, 1);
        assert_eq!(out.shape(), &[8, 4]);
        // Compare via the standard b too (any output works — we're
        // exercising the path).
        let _ = b;
    }

    /// CPU fallback below the FLOP threshold (line 111-112).  Same
    /// shape but threshold so high the dispatch never goes GPU.
    #[test]
    fn matmul_below_threshold_falls_back_to_cpu() {
        let m = backend();
        let a = Array2::<f32>::from_shape_vec((2, 2), vec![1.0f32; 4]).unwrap();
        let b = Array2::<f32>::from_shape_vec((2, 2), vec![1.0f32; 4]).unwrap();
        let out = m
            .f32_ops
            .matmul(&m.queue, &m.bufs, a.view(), b.view(), usize::MAX);
        assert_eq!(out.shape(), &[2, 2]);
    }

    /// Dimensions whose activation is exactly one page, so the page-aligned
    /// (no-copy) buffer path is a candidate for it.
    const ROWS: usize = 8;
    const INNER: usize = crate::buffers::PAGE_SIZE / std::mem::size_of::<f32>() / ROWS;
    const COLS: usize = 16;

    fn ramp(rows: usize, cols: usize, scale: f32) -> Array2<f32> {
        Array2::from_shape_fn((rows, cols), |(r, c)| {
            ((r * 31 + c * 7) % 13) as f32 * scale - 1.0
        })
    }

    fn assert_close(got: &Array2<f32>, want: &Array2<f32>, what: &str) {
        for (g, w) in got.iter().zip(want.iter()) {
            assert!(
                (g - w).abs() <= 1e-2 * w.abs().max(1.0),
                "{what}: {g} vs {w}"
            );
        }
    }

    /// An activation buffer is reused in place between calls, so the second
    /// product must see the second contents. With `A` cached by address the
    /// GPU multiplied the first call's activation again.
    #[test]
    fn a_reused_activation_address_is_not_served_from_the_cache() {
        let m = backend();
        let b = ramp(INNER, COLS, 0.5);
        let b_t = b.t().as_standard_layout().into_owned();
        // One row more than a page, so the activation takes the COPYING path:
        // a no-copy buffer would happen to track the new contents.
        let rows = ROWS + 1;
        let mut a = ramp(rows, INNER, 0.25);
        let first = m.f32_ops.matmul(&m.queue, &m.bufs, a.view(), b.view(), 1);
        assert_close(&first, &a.dot(&b), "matmul, first contents");
        m.f32_ops
            .matmul_transb(&m.queue, &m.bufs, a.view(), b_t.view(), 1);

        a.assign(&ramp(rows, INNER, -2.0));
        let want = a.dot(&b);
        let got = m.f32_ops.matmul(&m.queue, &m.bufs, a.view(), b.view(), 1);
        assert_close(&got, &want, "matmul, second contents");
        let got = m
            .f32_ops
            .matmul_transb(&m.queue, &m.bufs, a.view(), b_t.view(), 1);
        assert_close(&got, &want, "matmul_transb, second contents");
    }

    /// Same requirement for a page-aligned activation, where the cache would
    /// have kept a no-copy buffer over memory the caller frees.
    #[test]
    fn a_page_aligned_activation_never_enters_the_cache() {
        let m = backend();
        let mut page = memmap2::MmapMut::map_anon(crate::buffers::PAGE_SIZE).expect("anon mmap");
        let a = ramp(ROWS, INNER, 0.25);
        for (dst, v) in page.as_chunks_mut::<4>().0.iter_mut().zip(a.iter()) {
            dst.copy_from_slice(&v.to_ne_bytes());
        }
        // SAFETY: the mapping is page-aligned, exactly ROWS * INNER f32s long,
        // and outlives the view.
        let view =
            unsafe { ArrayView2::from_shape_ptr((ROWS, INNER), page.as_ptr() as *const f32) };
        let b = ramp(INNER, COLS, 0.5);
        let before = m.bufs.len();
        let got = m.f32_ops.matmul(&m.queue, &m.bufs, view, b.view(), 1);
        assert_close(&got, &a.dot(&b), "page-aligned activation");
        assert_eq!(m.bufs.len(), before + 1, "only the weight may be cached");
    }

    /// Layout-converted copies of either operand are temporaries: nothing may
    /// be cached for them.
    #[test]
    fn layout_converted_operands_never_enter_the_cache() {
        let m = backend();
        let a_t = ramp(INNER, ROWS, 0.25);
        let b_t = ramp(COLS, INNER, 0.5);
        let before = m.bufs.len();
        let got = m.f32_ops.matmul(&m.queue, &m.bufs, a_t.t(), b_t.t(), 1);
        assert_close(&got, &a_t.t().dot(&b_t.t()), "matmul");
        let b = b_t.t().as_standard_layout().into_owned();
        let got = m
            .f32_ops
            .matmul_transb(&m.queue, &m.bufs, a_t.t(), b.t(), 1);
        assert_close(&got, &a_t.t().dot(&b), "matmul_transb");
        assert_eq!(m.bufs.len(), before, "a temporary copy was cached");
    }
}
