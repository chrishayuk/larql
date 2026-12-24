//! Whether one segment's tensor table describes bytes that are there.
//!
//! The table is what execution reads through. One that names a tensor twice,
//! overlaps two, or runs past the file binds one operand to another's bytes,
//! and every hash in the directory still matches.

use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom};

use larql_models::inventory::derive::element_bytes;

use super::super::encode::segment::SegmentTensor;
use crate::error::VindexError;

/// Bytes compared at a time when a table names one tensor twice.
const COMPARE_BUF: u64 = 1 << 16;

/// Every defect in `tensors`, over the `payload_bytes` that begin at
/// `payload_start` of `segment`.
///
/// A name listed twice is a defect only when the two disagree. An encode
/// whose object has overlapping bindings stores the shared tensor once per
/// binding, and containers written that way are in use; whichever copy a
/// reader takes, it reads the same bytes.
///
/// The reader already refused any extent or shape that cannot be computed
/// (`segment::read_segment_header`), so the sums here do not wrap.
pub(super) fn defects(
    segment: &mut (impl Read + Seek),
    payload_start: u64,
    tensors: &[SegmentTensor],
    payload_bytes: u64,
) -> Result<Vec<String>, VindexError> {
    let mut found = Vec::new();
    let mut names: BTreeMap<&str, &SegmentTensor> = BTreeMap::new();
    for t in tensors {
        if let Some(first) = names.insert(&t.name, t) {
            let fits = first.offset.max(t.offset) + t.len <= payload_bytes;
            let same = (&first.dtype, &first.shape, first.len) == (&t.dtype, &t.shape, t.len)
                && fits
                && same_bytes(
                    segment,
                    payload_start + first.offset,
                    payload_start + t.offset,
                    t.len,
                )?;
            if !same {
                found.push(format!(
                    "tensor `{}` is listed twice with different contents",
                    t.name
                ));
            }
        }
        if t.offset + t.len > payload_bytes {
            found.push(format!(
                "tensor `{}` ends at byte {} of a {payload_bytes}-byte payload",
                t.name,
                t.offset + t.len
            ));
        }
        // Only plain scalars have a length the shape alone decides. A packed
        // encoding's length is its codec's to judge.
        if let Some(width) = element_bytes(&t.dtype) {
            let expected = t.shape.iter().product::<usize>() as u64 * width as u64;
            if t.len != expected {
                found.push(format!(
                    "tensor `{}` is {} bytes; {:?} {} elements are {expected}",
                    t.name, t.len, t.shape, t.dtype
                ));
            }
        }
    }
    let mut by_offset: Vec<&SegmentTensor> = tensors.iter().filter(|t| t.len > 0).collect();
    by_offset.sort_by_key(|t| t.offset);
    for pair in by_offset.windows(2) {
        if pair[0].offset + pair[0].len > pair[1].offset {
            found.push(format!(
                "tensors `{}` and `{}` overlap",
                pair[0].name, pair[1].name
            ));
        }
    }
    Ok(found)
}

/// Whether `len` bytes at `a` and at `b` are equal.
fn same_bytes(
    file: &mut (impl Read + Seek),
    a: u64,
    b: u64,
    len: u64,
) -> Result<bool, VindexError> {
    let mut done = 0;
    while done < len {
        let step = COMPARE_BUF.min(len - done);
        let mut chunk_at = |at: u64| -> std::io::Result<Vec<u8>> {
            let mut chunk = vec![0u8; step as usize];
            file.seek(SeekFrom::Start(at + done))?;
            file.read_exact(&mut chunk)?;
            Ok(chunk)
        };
        if chunk_at(a)? != chunk_at(b)? {
            return Ok(false);
        }
        done += step;
    }
    Ok(true)
}
