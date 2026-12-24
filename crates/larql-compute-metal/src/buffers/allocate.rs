//! Allocating the GPU buffers that back weights.
//!
//! `metal-rs` types `newBufferWithBytes…` as infallible, but Metal returns
//! `nil` when the length exceeds the device's `maxBufferLength` or the
//! allocation fails. A kernel bound to a nil buffer reads zeros and reports
//! success, so the pointer is checked here, before a `Buffer` is built from it.

use std::ffi::c_void;

use metal::foreign_types::ForeignType;
use metal::{Buffer, MTLBuffer, MTLResourceOptions};
use objc::{msg_send, sel, sel_impl};

use super::BufferCache;

impl BufferCache {
    /// A no-copy buffer over `[ptr, ptr + bytes)`, or `None` when Metal cannot
    /// create one.
    ///
    /// `ptr` and `bytes` must be page-aligned, and the mapping must outlive
    /// every use of the returned buffer.
    pub(super) fn try_no_copy(&self, ptr: *const c_void, bytes: usize) -> Option<Buffer> {
        if bytes as u64 > self.device.max_buffer_length() {
            return None;
        }
        // SAFETY: the selector and argument types match
        // `-[MTLDevice newBufferWithBytesNoCopy:length:options:deallocator:]`.
        // A nil deallocator leaves the memory owned by the caller. The method
        // returns a +1 reference or nil.
        unsafe {
            let raw: *mut MTLBuffer = msg_send![self.device.as_ref(),
                newBufferWithBytesNoCopy: ptr
                length: bytes as u64
                options: MTLResourceOptions::StorageModeShared
                deallocator: std::ptr::null::<c_void>()];
            owned(raw)
        }
    }

    /// A buffer holding a copy of `data`, or `None` when Metal cannot create
    /// one.
    fn try_copied(&self, data: &[u8]) -> Option<Buffer> {
        if data.len() as u64 > self.device.max_buffer_length() {
            return None;
        }
        // SAFETY: the selector and argument types match
        // `-[MTLDevice newBufferWithBytes:length:options:]`, which copies
        // `length` bytes from a live slice of that length and returns a +1
        // reference or nil.
        unsafe {
            let raw: *mut MTLBuffer = msg_send![self.device.as_ref(),
                newBufferWithBytes: data.as_ptr() as *const c_void
                length: data.len() as u64
                options: MTLResourceOptions::StorageModeShared];
            owned(raw)
        }
    }

    /// The buffer a cached weight is served from: no-copy when page-aligned,
    /// a copy otherwise.
    ///
    /// # Panics
    ///
    /// When Metal cannot create the buffer. The accessors above this have no
    /// error channel, and the alternative is a decode over zeroed weights.
    pub(super) fn allocate_weights(&self, data: &[u8]) -> Buffer {
        let ptr = data.as_ptr() as *const c_void;
        let buf = if Self::is_page_aligned(ptr, data.len()) {
            self.try_no_copy(ptr, data.len())
        } else {
            self.try_copied(data)
        };
        buf.unwrap_or_else(|| {
            panic!(
                "Metal could not create a buffer for a {}-byte weight tensor (this device's \
                 maximum buffer length is {} bytes). Run this model on the CPU backend, or use \
                 a smaller or more quantised one.",
                data.len(),
                self.device.max_buffer_length()
            )
        })
    }
}

/// Take ownership of a +1 reference, or `None` for nil.
///
/// # Safety
///
/// `raw` must be nil or an `MTLBuffer` whose reference the caller owns.
unsafe fn owned(raw: *mut MTLBuffer) -> Option<Buffer> {
    // SAFETY: non-nil and owned, per this function's contract.
    (!raw.is_null()).then(|| unsafe { Buffer::from_ptr(raw) })
}
