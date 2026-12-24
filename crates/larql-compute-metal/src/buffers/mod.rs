//! Metal GPU buffer management — caching, zero-copy mmap, transient allocation.
//!
//! Weight buffers (mmap'd, constant) are cached by pointer address.
//! Transient buffers (Q8 input, activation, output) are allocated fresh each call.
//! Page-aligned mmap data uses newBufferWithBytesNoCopy (zero-copy GPU access).

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Mutex;

use metal::*;

mod allocate;
mod regions;
pub mod residency;

/// Cache key: (pointer address, byte length) of the source data.
type CacheKey = (usize, usize);

/// Apple Silicon page size (16KB).
pub const PAGE_SIZE: usize = 16384;

/// Buffer cache for Metal GPU buffers.
/// Weight matrices from mmap'd files have stable addresses — their GPU buffers
/// are created once and reused for all subsequent calls.
/// Scratch output buffers are pooled by size — `output()` returns an existing
/// buffer of the requested size rather than calling `device.new_buffer` each
/// time. This eliminates ~21 GPU allocations per decode step which were the
/// dominant CPU overhead for large models (31B: 86KB × 21 = ~200ms/token).
pub struct BufferCache {
    device: Device,
    cache: Mutex<HashMap<CacheKey, Buffer>>,
    /// Pool of pre-allocated scratch buffers keyed by byte length.
    /// Each entry is a Vec of available (not currently in use) buffers.
    /// Grows on first use; reused on subsequent decode steps.
    scratch_pool: Mutex<HashMap<u64, Vec<Buffer>>>,
    /// Registered whole-mmap weight regions for zero-copy sub-slice
    /// resolution — see `regions.rs`.
    regions: Mutex<Vec<regions::Region>>,
    /// Explicit residency for the registered regions. `None` under the
    /// implicit arm or on a runtime without `MTLResidencySet`.
    residency: Mutex<Option<residency::ResidencySet>>,
}

impl BufferCache {
    pub fn new(device: &Device) -> Self {
        Self {
            device: device.clone(),
            cache: Mutex::new(HashMap::new()),
            scratch_pool: Mutex::new(HashMap::new()),
            regions: Mutex::new(Vec::new()),
            residency: Mutex::new(None),
        }
    }

    /// Get or create a cached GPU buffer for f32 data.
    /// Uses zero-copy for page-aligned mmap data, copies otherwise.
    /// Empty slices (absent optional weight arrays such as Q4_K scale vectors)
    /// return a minimal 4-byte stub — Metal rejects zero-length allocations.
    ///
    /// # Contract
    ///
    /// Same as [`Self::get_bytes`], and the same map: the key is the address
    /// and byte length, so `data` must live as long as the cache and never
    /// change. Activations and layout-converted copies must use
    /// [`Self::transient_from_f32`]. Debug builds verify contents on every hit.
    pub fn get_f32(&self, data: &[f32]) -> Buffer {
        if data.is_empty() {
            // All empty-slice calls share the same stub key so the stub is
            // allocated once and reused.
            let stub_key: CacheKey = (0, 0);
            let mut cache = self.cache.lock().unwrap();
            if let Some(buf) = cache.get(&stub_key) {
                return buf.clone();
            }
            let buf = self
                .device
                .new_buffer(4, MTLResourceOptions::StorageModeShared);
            cache.insert(stub_key, buf.clone());
            return buf;
        }

        self.get_cached(f32_as_bytes(data))
    }

    /// Get or create a cached GPU buffer for raw byte data (Q4 packed weights).
    /// Uses zero-copy for page-aligned mmap data.
    /// Empty slices return a minimal 4-byte stub (see `get_f32` for rationale).
    ///
    /// # Contract
    ///
    /// The cache key is `(data.as_ptr(), data.len())` — **address identity, not
    /// content**. That is sound only while `data` points into an allocation that
    /// outlives the cache and never changes, which is what mmap'd weight data
    /// is. Passing a temporary `Vec` is a **silent correctness bug**: the
    /// allocator may hand the same address to a later, different temporary of
    /// equal length, and this returns the earlier buffer.
    ///
    /// Debug builds verify contents on every hit and panic on mismatch. Release
    /// builds cannot afford the compare (it is a full pass over the weights), so
    /// ephemeral data must use [`Self::uncached_bytes`] instead.
    pub fn get_bytes(&self, data: &[u8]) -> Buffer {
        if data.is_empty() {
            let stub_key: CacheKey = (1, 0);
            let mut cache = self.cache.lock().unwrap();
            if let Some(buf) = cache.get(&stub_key) {
                return buf.clone();
            }
            let buf = self
                .device
                .new_buffer(4, MTLResourceOptions::StorageModeShared);
            cache.insert(stub_key, buf.clone());
            return buf;
        }

        self.get_cached(data)
    }

    /// The shared lookup behind [`Self::get_f32`] and [`Self::get_bytes`].
    /// Keyed on BYTE length for both, so an f32 view and a byte view of the
    /// same address share an entry only when they cover the same bytes.
    fn get_cached(&self, data: &[u8]) -> Buffer {
        let key: CacheKey = (data.as_ptr() as usize, data.len());
        let mut cache = self.cache.lock().unwrap();
        if let Some(buf) = cache.get(&key) {
            debug_assert!(
                Self::contents_match(buf, data),
                "BufferCache aliasing: a cached buffer at the same (ptr, len) holds \
                 DIFFERENT bytes. `get_f32` and `get_bytes` cache on address \
                 identity, so they are only valid for allocations that live for the \
                 process and never change — mmap'd weights. A temporary Vec whose \
                 address the allocator later reuses will silently return the earlier \
                 buffer. Use `transient_from_f32` or `uncached_bytes` for \
                 ephemeral data."
            );
            return buf.clone();
        }
        let buf = self.allocate_weights(data);
        cache.insert(key, buf.clone());
        buf
    }

    /// True when `buf`'s bytes equal `data` — debug-only cache validation.
    fn contents_match(buf: &Buffer, data: &[u8]) -> bool {
        if buf.length() as usize != data.len() {
            return false;
        }
        // SAFETY: shared-storage buffers expose their bytes for the buffer's
        // lifetime, and `buf` is borrowed for the duration of the comparison.
        let got = unsafe { std::slice::from_raw_parts(buf.contents() as *const u8, data.len()) };
        got == data
    }

    /// An uncached GPU buffer for byte data whose allocation is ephemeral.
    ///
    /// Use this for anything built on the fly — offset tables, per-call index
    /// lists — where address identity says nothing about content. Always copies,
    /// so the caller's buffer may be dropped immediately afterwards.
    ///
    /// **This is the safe default; [`Self::get_bytes`] is the optimisation.**
    /// Caching on `(ptr, len)` is what keeps decode from re-uploading
    /// gigabytes of weights per token, so the serving path must keep using
    /// it — its operands are mmap'd and satisfy the contract. Everything
    /// else should come here. `diag/` in particular builds synthetic
    /// weights in locals and uploads once, outside the timed region, so it
    /// gains nothing from the cache and carries all of its risk: a freed
    /// local's address reused by the next arm's same-sized tensor returns
    /// the *previous* arm's buffer, and since the aliasing guard in
    /// `get_bytes` is a `debug_assert!`, a release-mode benchmark would
    /// report a number computed on the wrong weights with no symptom.
    pub fn uncached_bytes(&self, data: &[u8]) -> Buffer {
        if data.is_empty() {
            return self
                .device
                .new_buffer(4, MTLResourceOptions::StorageModeShared);
        }
        self.device.new_buffer_with_data(
            data.as_ptr() as *const c_void,
            data.len() as u64,
            MTLResourceOptions::StorageModeShared,
        )
    }

    /// Create a transient buffer (NOT cached — contents change each call).
    /// Used for Q8 input vectors, activations, and output buffers.
    pub fn transient_from_i8(&self, data: &[i8]) -> Buffer {
        self.device.new_buffer_with_data(
            data.as_ptr() as *const c_void,
            data.len() as u64,
            MTLResourceOptions::StorageModeShared,
        )
    }

    /// Create a transient buffer from f32 data.
    pub fn transient_from_f32(&self, data: &[f32]) -> Buffer {
        self.device.new_buffer_with_data(
            data.as_ptr() as *const c_void,
            (data.len() * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        )
    }

    /// Create a transient buffer from raw bytes. Used for staging concatenated
    /// Q4K expert weight slices before a GPU matvec dispatch.
    pub fn transient_from_bytes(&self, data: &[u8]) -> Buffer {
        if data.is_empty() {
            return self
                .device
                .new_buffer(4, MTLResourceOptions::StorageModeShared);
        }
        self.device.new_buffer_with_data(
            data.as_ptr() as *const c_void,
            data.len() as u64,
            MTLResourceOptions::StorageModeShared,
        )
    }

    /// Create an empty output buffer of given byte size.
    /// Return a scratch output buffer of at least `bytes` bytes.
    /// Reuses a pooled buffer when one of the exact size is available,
    /// otherwise allocates once and adds it to the pool for future calls.
    /// Callers treat the buffer as write-before-read scratch space.
    pub fn output(&self, bytes: u64) -> Buffer {
        let mut pool = self.scratch_pool.lock().unwrap();
        if let Some(buf) = pool.entry(bytes).or_default().pop() {
            // A fresh Metal buffer arrives zeroed; a recycled one carries
            // its previous tenant's bytes. Any caller that writes less
            // than it reads therefore behaves differently once the pool
            // has been churned — see `ENV_ZERO_POOLED_BUFFERS`, which
            // exists to tell that defect apart from a real race.
            if larql_compute::options::env_flag(larql_compute::options::ENV_ZERO_POOLED_BUFFERS) {
                let ptr = buf.contents();
                if !ptr.is_null() {
                    // SAFETY: shared-storage buffer of exactly `bytes`
                    // bytes, and the pool is keyed by that length. No GPU
                    // work can be in flight against it: `recycle` is only
                    // legal after `wait_until_completed`.
                    unsafe { std::ptr::write_bytes(ptr as *mut u8, 0, bytes as usize) };
                }
            }
            return buf;
        }
        self.device
            .new_buffer(bytes, MTLResourceOptions::StorageModeShared)
    }

    /// A weight allocation as `(buffer, byte offset)`, preferring the
    /// REGISTERED REGION it lies in.
    ///
    /// `get_bytes` would return a buffer of its own over the same pages
    /// — correct, and a different `MTLBuffer` from the one
    /// `seal_residency` put in the residency set. Metal then re-declares
    /// residency for the bound object on every command buffer, which the
    /// residency set was supposed to remove: measured at 86 ms a token
    /// against 29.5 with the set, over a ~24 GiB working set, for the
    /// SAME dispatches. Resolving into the region makes the bound buffer
    /// the resident one.
    ///
    /// Falls back to `get_bytes` at offset 0 when nothing was
    /// registered, so a caller that never declared its weights still
    /// works — just slower, which is the pre-existing behaviour.
    pub fn weights(&self, data: &[u8]) -> (Buffer, u64) {
        regions::region_resolution_enabled()
            .then(|| self.resolve_region(data))
            .flatten()
            .unwrap_or_else(|| (self.get_bytes(data), 0))
    }

    /// A fresh zeroed buffer, never pooled.
    ///
    /// NOT `output`: that recycles, and a recycled buffer carries its
    /// previous tenant's bytes. Persistent state — a recurrent matrix, a
    /// convolution window — must start at zero and must not be handed
    /// back to the pool while a sequence is still using it.
    pub fn zeroed(&self, bytes: u64) -> Buffer {
        // Metal guarantees a freshly created buffer arrives zeroed.
        self.device
            .new_buffer(bytes, MTLResourceOptions::StorageModeShared)
    }

    /// Return a scratch buffer to the pool after it is no longer needed.
    /// Must be called after `cmd.wait_until_completed()` — the GPU must
    /// have finished writing before the buffer is recycled.
    pub fn recycle(&self, buf: Buffer) {
        let bytes = buf.length();
        self.scratch_pool
            .lock()
            .unwrap()
            .entry(bytes)
            .or_default()
            .push(buf);
    }

    /// Number of cached buffers (for diagnostics).
    pub fn len(&self) -> usize {
        self.cache.lock().unwrap().len()
    }

    /// Whether the cache is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn is_page_aligned(ptr: *const c_void, bytes: usize) -> bool {
        (ptr as usize).is_multiple_of(PAGE_SIZE) && bytes.is_multiple_of(PAGE_SIZE)
    }
}

/// The bytes behind an f32 slice, for keying and comparing cached weights.
fn f32_as_bytes(data: &[f32]) -> &[u8] {
    // SAFETY: every f32 is four initialised bytes, `u8` has no alignment
    // requirement, and the result borrows `data`.
    unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data)) }
}

/// RAII guard that returns scratch buffers to the pool when dropped.
/// Create one per decode step; it holds clones of all output buffers allocated
/// via `BufferCache::output`. Dropping the guard (at any function-exit path,
/// including early returns) recycles all held buffers automatically.
///
/// **Invariant**: only drop after `cmd.wait_until_completed()` so the GPU has
/// finished writing. The decode functions satisfy this: the guard is created
/// early, but by the time it drops the final command buffer has been waited on.
pub struct ScratchGuard<'a> {
    bufs: Vec<Buffer>,
    cache: &'a BufferCache,
}

impl<'a> ScratchGuard<'a> {
    pub fn new(cache: &'a BufferCache) -> Self {
        Self {
            bufs: Vec::new(),
            cache,
        }
    }

    /// Track a buffer for recycling. Call once per `BufferCache::output()` call.
    pub fn track(&mut self, buf: &Buffer) {
        self.bufs.push(buf.clone());
    }
}

impl Drop for ScratchGuard<'_> {
    fn drop(&mut self) {
        for buf in self.bufs.drain(..) {
            self.cache.recycle(buf);
        }
    }
}

/// Read `len` f32 values from a completed Metal buffer.
///
/// # Safety (encapsulated)
/// The caller must ensure the buffer has been committed and completed
/// (i.e., `cmd.wait_until_completed()` has returned) before calling this.
/// The pointer is valid for the buffer's lifetime — we immediately copy
/// into a new Vec, so no dangling reference is possible.
///
/// # Panics
/// Panics if the buffer's contents pointer is null or the buffer is
/// smaller than `len * sizeof(f32)` bytes. Use [`try_read_buffer_f32`]
/// in paths where alloc may legitimately fail (low-GPU-memory benches).
pub fn read_buffer_f32(buf: &metal::Buffer, len: usize) -> Vec<f32> {
    try_read_buffer_f32(buf, len)
        .expect("Metal buffer contents pointer is null or buffer is undersized")
}

/// Fallible read: returns `None` if the buffer's contents pointer is
/// null or the buffer is smaller than `len * sizeof(f32)` bytes.
///
/// Metal's `newBufferWithBytes:length:options:` can return a buffer
/// whose `contents()` is null when the device is out of memory — the
/// Rust binding doesn't surface that as `None`, so callers that may
/// dispatch very large buffers (the 2.5 GB lm-head bench shape, for
/// example) use this to fall back rather than panic.
pub fn try_read_buffer_f32(buf: &metal::Buffer, len: usize) -> Option<Vec<f32>> {
    let ptr = buf.contents() as *const f32;
    if ptr.is_null() {
        return None;
    }
    if (buf.length() as usize) < len * std::mem::size_of::<f32>() {
        return None;
    }
    // SAFETY: ptr is non-null, buffer is large enough, and the command
    // buffer has completed (caller invariant). Data is immediately
    // copied into a new Vec, so no dangling reference is possible.
    Some(unsafe { std::slice::from_raw_parts(ptr, len).to_vec() })
}

#[cfg(test)]
mod tests;
