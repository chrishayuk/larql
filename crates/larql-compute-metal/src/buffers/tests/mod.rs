//! Tests for the buffer cache: address keying, copies, pooling, refusals.

use super::*;

// `dev()` previously returned `Option<Device>` so each test could
// early-return on non-Metal hosts.  Since this module is already
// `#[cfg(all(feature = "gpu", target_os = "macos"))]`-gated by
// `lib.rs`, no test runner that compiles these tests is missing a
// Metal device — the early-return branch was permanently dead
// (uncovered region count: 10).  Panic on a missing device instead;
// we only reach this path on a misconfigured runner where failure
// is the right outcome.
fn dev() -> Device {
    Device::system_default().expect("Metal device available on test host")
}

/// `get_f32` caches by (pointer, len). The same slice handed in
/// twice must return the same Buffer (one allocation, two clones).
#[test]
fn get_f32_caches_by_slice_identity() {
    let d = dev();
    let cache = BufferCache::new(&d);
    let data = vec![1.0f32, 2.0, 3.0, 4.0];
    assert_eq!(cache.len(), 0);
    let b1 = cache.get_f32(&data);
    let b2 = cache.get_f32(&data);
    assert_eq!(cache.len(), 1, "second call must hit cache, not allocate");
    // Same underlying GPU buffer.
    assert_eq!(b1.gpu_address(), b2.gpu_address());
}

/// Distinct slices → distinct cache entries even if contents
/// happen to be byte-identical (cache key is pointer+len, not value).
#[test]
fn get_f32_distinct_slices_get_distinct_buffers() {
    let d = dev();
    let cache = BufferCache::new(&d);
    let a = vec![1.0f32; 16];
    let b = vec![1.0f32; 16];
    let _ = cache.get_f32(&a);
    let _ = cache.get_f32(&b);
    assert_eq!(cache.len(), 2);
}

/// Empty f32 slice → reused 4-byte stub. Metal rejects 0-length
/// allocations, so the cache returns a single shared stub buffer.
#[test]
fn get_f32_empty_slice_returns_shared_stub() {
    let d = dev();
    let cache = BufferCache::new(&d);
    let empty: Vec<f32> = vec![];
    let b1 = cache.get_f32(&empty);
    let b2 = cache.get_f32(&empty);
    assert_eq!(cache.len(), 1, "empty slices share one stub");
    assert_eq!(b1.length(), 4);
    assert_eq!(b1.gpu_address(), b2.gpu_address());
}

/// `get_bytes` empty stub keyed separately from `get_f32` empty
/// stub (cache keys are different — `(0,0)` vs `(1,0)`).
#[test]
fn empty_f32_and_empty_bytes_have_separate_stubs() {
    let d = dev();
    let cache = BufferCache::new(&d);
    let _ = cache.get_f32(&[][..]);
    let _ = cache.get_bytes(&[][..]);
    assert_eq!(
        cache.len(),
        2,
        "f32 and bytes empty stubs are independent cache entries"
    );
}

/// `transient_from_*` does NOT cache. Ten calls = ten allocations.
#[test]
fn transient_buffers_are_not_cached() {
    let d = dev();
    let cache = BufferCache::new(&d);
    let data = vec![0.0f32; 64];
    let _b1 = cache.transient_from_f32(&data);
    let _b2 = cache.transient_from_f32(&data);
    assert_eq!(cache.len(), 0, "transient calls must not touch the cache");
}

/// `output(bytes)` returns a buffer of at least the requested
/// size (Metal may round up but never under).
#[test]
fn output_buffer_is_at_least_requested_size() {
    let d = dev();
    let cache = BufferCache::new(&d);
    let buf = cache.output(1024);
    assert!(buf.length() >= 1024);
    let buf2 = cache.output(1024);
    assert_eq!(cache.len(), 0, "output() does not cache");
    // Distinct allocations (different gpu_address).
    assert_ne!(buf.gpu_address(), buf2.gpu_address());
}

/// `read_buffer_f32` round-trips bytes written via the contents
/// pointer of a `transient_from_f32` buffer. Pin the
/// "buffer-finished → CPU read" contract.
#[test]
fn read_buffer_f32_round_trip() {
    let d = dev();
    let cache = BufferCache::new(&d);
    let src: Vec<f32> = (0..16).map(|i| i as f32 * 0.5).collect();
    let buf = cache.transient_from_f32(&src);
    let got = read_buffer_f32(&buf, src.len());
    assert_eq!(got, src);
}

/// `read_buffer_f32` panics on an undersized buffer.
#[test]
#[should_panic(expected = "buffer is undersized")]
fn read_buffer_f32_panics_when_buffer_undersized() {
    let d = dev();
    let cache = BufferCache::new(&d);
    let buf = cache.output(4); // 1 f32
    let _ = read_buffer_f32(&buf, 100); // ask for 100 → must panic
}

/// `try_read_buffer_f32` returns `None` on undersized buffer
/// instead of panicking — the bench-safe path.
#[test]
fn try_read_buffer_f32_none_when_buffer_undersized() {
    let d = dev();
    let cache = BufferCache::new(&d);
    let buf = cache.output(4); // 1 f32
    assert!(try_read_buffer_f32(&buf, 100).is_none());
}

/// `try_read_buffer_f32` round-trips like `read_buffer_f32` on a
/// healthy buffer — the fallible wrapper isn't supposed to lose
/// data, only avoid the panic.
#[test]
fn try_read_buffer_f32_round_trips_on_healthy_buffer() {
    let d = dev();
    let cache = BufferCache::new(&d);
    let src: Vec<f32> = (0..8).map(|i| i as f32 * 1.5).collect();
    let buf = cache.transient_from_f32(&src);
    assert_eq!(try_read_buffer_f32(&buf, src.len()), Some(src));
}

/// `get_bytes` empty slice returns the cached `(1,0)` stub on the
/// second call rather than allocating a new 4-byte buffer.
#[test]
fn get_bytes_empty_slice_reuses_cached_stub() {
    let d = dev();
    let cache = BufferCache::new(&d);
    let b1 = cache.get_bytes(&[][..]);
    let b2 = cache.get_bytes(&[][..]);
    assert_eq!(cache.len(), 1, "empty-bytes stub is reused, not realloc'd");
    assert_eq!(b1.gpu_address(), b2.gpu_address());
}

/// `transient_from_bytes` with empty input returns a fresh minimal
/// (4-byte) buffer each call — uncached, no stub reuse.
#[test]
fn transient_from_bytes_empty_returns_uncached_minimal_buffer() {
    let d = dev();
    let cache = BufferCache::new(&d);
    let b1 = cache.transient_from_bytes(&[][..]);
    let b2 = cache.transient_from_bytes(&[][..]);
    assert_eq!(b1.length(), 4);
    assert_eq!(b2.length(), 4);
    assert_eq!(
        cache.len(),
        0,
        "transient_from_bytes never touches the cache"
    );
    // Distinct allocations (uncached path).
    assert_ne!(b1.gpu_address(), b2.gpu_address());
}

/// `transient_from_bytes` non-empty path copies the data into a
/// fresh shared-storage buffer and does not cache.
#[test]
fn transient_from_bytes_nonempty_copies_data() {
    let d = dev();
    let cache = BufferCache::new(&d);
    let src: Vec<u8> = (0..64u8).collect();
    let buf = cache.transient_from_bytes(&src);
    assert!(buf.length() as usize >= src.len());
    assert_eq!(cache.len(), 0, "transient calls do not cache");
}

/// `transient_from_i8` copies an `i8` slice into a fresh buffer
/// the same way `transient_from_bytes` does for `u8`.  Coverage
/// pin for the i8 helper specifically — used by the Q8 quantised
/// input path.
#[test]
fn transient_from_i8_copies_data() {
    let d = dev();
    let cache = BufferCache::new(&d);
    let src: Vec<i8> = (-16..16).collect();
    let buf = cache.transient_from_i8(&src);
    assert!(buf.length() as usize >= src.len());
}

/// `output()` after `recycle()` returns the recycled buffer (pool
/// hit path), not a fresh allocation.  Verified by gpu_address
/// equality.
#[test]
fn output_pool_returns_recycled_buffer_on_size_match() {
    let d = dev();
    let cache = BufferCache::new(&d);
    let first = cache.output(2048);
    let first_addr = first.gpu_address();
    cache.recycle(first);

    let second = cache.output(2048);
    assert_eq!(
        second.gpu_address(),
        first_addr,
        "second output() of the same size should reuse the recycled buffer"
    );
}

/// `is_empty()` is the trait-friendly form of `len() == 0`.  Add
/// an explicit cover so the helper doesn't drift out of sync with
/// `len()`.
#[test]
fn is_empty_tracks_len_zero() {
    let d = dev();
    let cache = BufferCache::new(&d);
    assert!(cache.is_empty());
    let _ = cache.get_f32(&[1.0f32, 2.0, 3.0]);
    assert!(!cache.is_empty());
    assert_eq!(cache.len(), 1);
}

/// `ScratchGuard::track` collects buffers; the drop impl recycles
/// them into the underlying cache's scratch pool.  Verifies the
/// RAII contract by checking the second `output(size)` returns
/// the tracked buffer (pool-hit path).
#[test]
fn scratch_guard_recycles_tracked_buffers_on_drop() {
    let d = dev();
    let cache = BufferCache::new(&d);
    let first_addr = {
        let mut guard = ScratchGuard::new(&cache);
        let buf = cache.output(512);
        let addr = buf.gpu_address();
        guard.track(&buf);
        addr
        // guard drops here, recycling buf
    };
    let reused = cache.output(512);
    assert_eq!(
        reused.gpu_address(),
        first_addr,
        "ScratchGuard drop must recycle into the scratch pool"
    );
}

/// Regression: two same-length ephemeral tables must not share a buffer.
///
/// This is the K2 tournament bug. Two 64-byte offset tables were built as
/// temporaries; the allocator reused one address, `get_bytes` keyed on it,
/// and the second call returned the first table's buffer. Slot 0's offset is
/// 0 in both tables, so every check that looked only at slot 0 passed.
#[test]
fn uncached_bytes_never_aliases_two_ephemeral_tables() {
    let cache = BufferCache::new(&dev());
    let mk = |base: u32| -> Vec<u8> { (0..16u32).flat_map(|i| (base + i).to_ne_bytes()).collect() };
    // Built and dropped in sequence, so the allocator is free to reuse the
    // address — exactly the shape that broke.
    let a = cache.uncached_bytes(&mk(0));
    let b = cache.uncached_bytes(&mk(1000));
    assert!(
        BufferCache::contents_match(&a, &mk(0)),
        "first table corrupted"
    );
    assert!(
        BufferCache::contents_match(&b, &mk(1000)),
        "second table aliased the first"
    );
}

/// Regression for the cold-rotate collapse in `diag::kernel_profile`.
///
/// Building a temporary inside a `map` and handing it to the address-keyed
/// cache produced 8 handles to ONE buffer, so every "cold" measurement
/// re-read a partially cache-resident buffer and overstated bandwidth.
/// `uncached_bytes` copies, so the temporary may die and each call is fresh.
#[test]
fn uncached_bytes_keeps_a_rotation_rotating() {
    let cache = BufferCache::new(&dev());
    let bufs: Vec<_> = (0..8u8)
        .map(|i| {
            let w: Vec<u8> = (0..4096u32).map(|j| (j as u8).wrapping_add(i)).collect();
            cache.uncached_bytes(&w)
        })
        .collect();
    let addrs: std::collections::BTreeSet<usize> =
        bufs.iter().map(|b| b.contents() as usize).collect();
    assert_eq!(
        addrs.len(),
        bufs.len(),
        "rotation collapsed to {} buffers",
        addrs.len()
    );
}

#[test]
fn contents_match_detects_a_stale_buffer() {
    let cache = BufferCache::new(&dev());
    let buf = cache.uncached_bytes(&[1u8, 2, 3, 4]);
    assert!(BufferCache::contents_match(&buf, &[1, 2, 3, 4]));
    assert!(
        !BufferCache::contents_match(&buf, &[1, 2, 3, 5]),
        "content change must be seen"
    );
    assert!(
        !BufferCache::contents_match(&buf, &[1, 2, 3]),
        "length change must be seen"
    );
}

#[test]
fn uncached_bytes_tolerates_an_empty_slice() {
    let cache = BufferCache::new(&dev());
    assert!(cache.uncached_bytes(&[]).length() >= 4);
}

/// The f32 path has the same address-identity contract as the byte path, so
/// it carries the same debug check: contents changed behind a cached address
/// must be caught, not served stale.
#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "BufferCache aliasing")]
fn get_f32_panics_when_a_cached_address_changes_contents() {
    let cache = BufferCache::new(&dev());
    let mut data = vec![1.0f32; 16];
    let _ = cache.get_f32(&data);
    data[3] = 2.0;
    let _ = cache.get_f32(&data);
}

/// Sixteen bytes and sixteen floats at one address are different data. Keyed
/// on element count they collided, and the floats were served a 16-byte
/// buffer.
#[test]
fn f32_and_byte_views_of_one_address_do_not_collide() {
    let cache = BufferCache::new(&dev());
    let data: Vec<f32> = (0..16).map(|i| i as f32).collect();
    let bytes = cache.get_bytes(&f32_as_bytes(&data)[..16]);
    let floats = cache.get_f32(&data);
    assert_eq!(bytes.length(), 16);
    assert_eq!(floats.length(), 64);
    assert_eq!(read_buffer_f32(&floats, data.len()), data);
}

/// A page-aligned, page-multiple weight is bound in place.
#[test]
fn a_page_aligned_weight_is_not_copied() {
    let cache = BufferCache::new(&dev());
    let page = memmap2::MmapMut::map_anon(PAGE_SIZE).expect("anon mmap");
    let buf = cache.get_bytes(&page);
    assert_eq!(buf.contents() as usize, page.as_ptr() as usize);
}

/// One page more than Metal will put in a buffer. Anonymous and never
/// touched, so it costs address space only.
fn oversized_mapping(d: &Device) -> memmap2::MmapMut {
    let max = d.max_buffer_length() as usize;
    memmap2::MmapOptions::new()
        .len((max / PAGE_SIZE + 1) * PAGE_SIZE)
        .no_reserve_swap()
        .map_anon()
        .expect("reserve address space")
}

/// Metal answers an over-long request with nil. Bound to a kernel that reads
/// as zeros, so it must stop here and name the limit.
#[test]
#[should_panic(expected = "maximum buffer length")]
fn a_weight_longer_than_metal_allows_is_refused() {
    let d = dev();
    let cache = BufferCache::new(&d);
    let _ = cache.get_bytes(&oversized_mapping(&d));
}

/// The copying arm has the same limit.
#[test]
#[should_panic(expected = "maximum buffer length")]
fn an_unaligned_weight_longer_than_metal_allows_is_refused() {
    let d = dev();
    let cache = BufferCache::new(&d);
    let _ = cache.get_bytes(&oversized_mapping(&d)[1..]);
}

/// A region Metal cannot wrap is not registered, so callers stage copies
/// instead of binding offsets into nil.
#[test]
fn a_region_longer_than_metal_allows_is_not_registered() {
    let d = dev();
    let cache = BufferCache::new(&d);
    let mapping = oversized_mapping(&d);
    assert!(!cache.register_region(&mapping));
    assert_eq!(cache.region_count(), 0);
    assert!(cache.resolve_region(&mapping[..64]).is_none());
}
