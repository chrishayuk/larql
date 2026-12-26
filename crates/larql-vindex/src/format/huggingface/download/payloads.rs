//! VINDEX3 payload verification at the moment a pull lands.
//!
//! The hub vouches for transport: a blob is the bytes the repo holds.
//! It says nothing about whether those bytes are the bytes the
//! container's own `index.json` seals — a repo whose segments were
//! re-uploaded under an old index, or one assembled to mislead, arrives
//! intact and wrong. Every runtime opener reads containers with payload
//! hashing off (it is a full read of the model), so the container's word
//! about itself is checked here: when a pull lands, and by
//! [`check_local_payloads`] before `larql run` executes a container whose
//! segments have changed since they last passed.
//!
//! # The marker is a cache optimisation, not an attestation
//!
//! A marker beside `index.json` holds the digest of the index whose
//! segments were last verified in this directory, so a pull that
//! fetches nothing does not re-hash the whole model. It says "this pull
//! path verified these bytes and has not replaced any since"; it does
//! NOT defend against a local process rewriting cached segments in
//! place. The cache is trusted as the user's filesystem. Independent
//! verification of what is on disk now is `larql verify`, which always
//! hashes.
//!
//! # Lifecycle
//!
//! [`PendingVerification::begin`] runs after `index.json` is in place and
//! BEFORE any segment is fetched. It records whether the marker vouched
//! for this exact index, then deletes it. Any replacement that follows —
//! completed, failed, or interrupted — therefore happens with no marker
//! on disk. [`PendingVerification::finish`] restores the marker only when
//! the pull fetched nothing and the marker had vouched for this index;
//! otherwise it hashes every segment and writes the marker (atomically,
//! via rename) only if all of them agree. A pull that never reaches
//! `finish` leaves no marker, and the next pull hashes.

use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use crate::error::VindexError;
use crate::format::filenames::INDEX_JSON;
use crate::format::vindex3::index::Vindex3Index;
use crate::format::vindex3::inspect::segment_digest_mismatch;

/// Beside `index.json`: the hex SHA-256 of the index whose segments were
/// last verified against it in this directory.
pub(super) const VERIFIED_MARKER: &str = ".larql-payloads-verified";

/// Written first, then renamed over [`VERIFIED_MARKER`].
const MARKER_STAGING_SUFFIX: &str = ".incomplete";

/// A pull's verification, opened before its segments are fetched.
#[must_use = "a pull that never finishes verification leaves no marker"]
pub(super) struct PendingVerification {
    dir: PathBuf,
    index_digest: String,
    previously_verified: bool,
}

impl PendingVerification {
    /// Invalidate the marker before anything in `dir` can be replaced.
    pub(super) fn begin(dir: &Path) -> Result<Self, VindexError> {
        let index_digest = digest_of_index(dir)?;
        let marker = dir.join(VERIFIED_MARKER);
        let previously_verified =
            std::fs::read_to_string(&marker).ok().as_deref() == Some(index_digest.as_str());
        remove_if_present(&marker)?;
        Ok(Self {
            dir: dir.to_path_buf(),
            index_digest,
            previously_verified,
        })
    }

    /// Verify (unless provably unnecessary) and re-arm the marker.
    pub(super) fn finish(self, fetched_any: bool) -> Result<(), VindexError> {
        // The index is re-read, not trusted from `begin`: if it changed
        // under the pull, the digest it is verified against must be its.
        let index_digest = digest_of_index(&self.dir)?;
        let unchanged = index_digest == self.index_digest;
        if !(self.previously_verified && unchanged && !fetched_any) {
            verify_segments(&self.dir)?;
        }
        write_marker(&self.dir, &index_digest)
    }
}

/// `begin` then `finish`: one pull whose fetching already happened.
#[cfg(test)]
pub(super) fn verify_v3_payloads(dir: &Path, fetched_any: bool) -> Result<(), VindexError> {
    PendingVerification::begin(dir)?.finish(fetched_any)
}

/// Whether `dir` already holds every file its `index.json` names. Presence
/// only: a cached container opens with no network, as it always has.
///
/// A routed programme's segment files are composed from its manifest rather
/// than named by the index, so such a container counts as present only once a
/// pull has verified it.
pub(super) fn named_files_present(dir: &Path) -> Result<bool, VindexError> {
    let index: Vindex3Index = serde_json::from_slice(&std::fs::read(dir.join(INDEX_JSON))?)
        .map_err(|e| VindexError::Parse(format!("parse {INDEX_JSON}: {e}")))?;
    if index.moe_manifest.is_some() {
        return Ok(
            std::fs::read_to_string(dir.join(VERIFIED_MARKER)).ok() == Some(digest_of_index(dir)?)
        );
    }
    Ok(index
        .representations
        .values()
        .map(|entry| entry.segment.as_str())
        .chain(index.system_graph.as_deref())
        .all(|file| dir.join(file).is_file()))
}

/// What [`check_local_payloads`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PayloadCheck {
    /// The container already passed, and no segment has changed since.
    AlreadyVerified,
    /// Every segment present was hashed and matched the index.
    Verified,
}

/// Check a container that is about to run against its own index, hashing
/// only when something could have changed.
///
/// The marker vouches here only while it names this exact index AND is
/// newer than every segment, so an edited or replaced segment is hashed
/// again. A process that rewrites a segment and restores its timestamp is
/// not caught: this finds damage, and `larql verify` always hashes.
///
/// `before_hashing` is told how many bytes are about to be read, because
/// that is a pause the caller has to explain. A segment that is absent is
/// left for the opener to report: a layer worker's container may not hold
/// them all, and no marker is written for one that does not.
pub fn check_local_payloads(
    dir: &Path,
    before_hashing: &mut dyn FnMut(u64),
) -> Result<PayloadCheck, VindexError> {
    let index_digest = digest_of_index(dir)?;
    let index: Vindex3Index = serde_json::from_slice(&std::fs::read(dir.join(INDEX_JSON))?)
        .map_err(|e| VindexError::Parse(format!("parse {INDEX_JSON}: {e}")))?;
    let before = present_segments(dir, &index)?;
    if marker_covers(dir, &index_digest, &before) {
        return Ok(PayloadCheck::AlreadyVerified);
    }
    before_hashing(before.values().map(|state| state.len).sum());
    let mut mismatches = Vec::new();
    let mut hashed = std::collections::BTreeSet::new();
    for entry in index.representations.values() {
        let segment = entry.segment.as_str();
        if before.contains_key(segment) && hashed.insert((segment, entry.segment_sha256.as_str())) {
            mismatches.extend(segment_digest_mismatch(dir, entry)?);
        }
    }
    if !mismatches.is_empty() {
        return Err(VindexError::PayloadDigestMismatch {
            container: dir.to_path_buf(),
            mismatches,
        });
    }
    // The marker also tells `named_files_present` that a routed container
    // is complete, which this check does not establish.
    let complete = index.moe_manifest.is_none()
        && index
            .representations
            .values()
            .all(|entry| before.contains_key(entry.segment.as_str()));
    if complete && present_segments(dir, &index)? == before {
        // A read-only container still runs; it is hashed again next time.
        let _ = write_marker(dir, &index_digest);
    }
    Ok(PayloadCheck::Verified)
}

/// What has to stay the same for an earlier hash of a segment to stand.
#[derive(Debug, PartialEq, Eq)]
struct SegmentState {
    len: u64,
    modified: std::time::SystemTime,
}

fn present_segments(
    dir: &Path,
    index: &Vindex3Index,
) -> Result<std::collections::BTreeMap<String, SegmentState>, VindexError> {
    let mut present = std::collections::BTreeMap::new();
    for entry in index.representations.values() {
        match std::fs::metadata(dir.join(&entry.segment)) {
            Ok(meta) => {
                let state = SegmentState {
                    len: meta.len(),
                    modified: meta.modified()?,
                };
                present.insert(entry.segment.clone(), state);
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }
    }
    Ok(present)
}

/// A segment as new as the marker does not count as covered: on a
/// filesystem with coarse timestamps it may have been written after it.
fn marker_covers(
    dir: &Path,
    index_digest: &str,
    segments: &std::collections::BTreeMap<String, SegmentState>,
) -> bool {
    let marker = dir.join(VERIFIED_MARKER);
    if std::fs::read_to_string(&marker).ok().as_deref() != Some(index_digest) {
        return false;
    }
    let Ok(verified_at) = std::fs::metadata(&marker).and_then(|m| m.modified()) else {
        return false;
    };
    segments.values().all(|state| state.modified < verified_at)
}

fn digest_of_index(dir: &Path) -> Result<String, VindexError> {
    Ok(format!(
        "{:x}",
        Sha256::digest(std::fs::read(dir.join(INDEX_JSON))?)
    ))
}

fn verify_segments(dir: &Path) -> Result<(), VindexError> {
    let index: Vindex3Index = serde_json::from_slice(&std::fs::read(dir.join(INDEX_JSON))?)
        .map_err(|e| VindexError::Parse(format!("parse {INDEX_JSON}: {e}")))?;
    let mut mismatches = Vec::new();
    for entry in index.representations.values() {
        match segment_digest_mismatch(dir, entry) {
            Ok(None) => {}
            Ok(Some(mismatch)) => mismatches.push(mismatch),
            Err(e) => mismatches.push(format!("`{}` cannot be read: {e}", entry.segment)),
        }
    }
    if mismatches.is_empty() {
        Ok(())
    } else {
        Err(VindexError::PayloadDigestMismatch {
            container: dir.to_path_buf(),
            mismatches,
        })
    }
}

fn write_marker(dir: &Path, index_digest: &str) -> Result<(), VindexError> {
    let marker = dir.join(VERIFIED_MARKER);
    let staging = dir.join(format!("{VERIFIED_MARKER}{MARKER_STAGING_SUFFIX}"));
    remove_if_present(&staging)?;
    std::fs::write(&staging, index_digest)?;
    std::fs::rename(&staging, &marker)?;
    Ok(())
}

fn remove_if_present(path: &Path) -> Result<(), VindexError> {
    match std::fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e.into()),
    }
}
