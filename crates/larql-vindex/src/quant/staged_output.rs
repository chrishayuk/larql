//! The output half shared by the vindex converters: build beside the
//! destination, prove the result loads, then swap it in.
//!
//! The previous output is removed last. A converter that cleared it first
//! destroyed the source when the two were one directory, and left nothing at
//! all when the conversion failed.

use std::path::{Path, PathBuf};

use crate::error::VindexError;
use crate::output_overlap::refuse_overlap;
use crate::{SilentLoadCallbacks, VectorIndex};

const STAGING_SUFFIX: &str = ".tmp";
const REPLACED_SUFFIX: &str = ".replaced";

/// An output directory under construction. Dropping it without
/// [`Self::promote`] removes what was staged and leaves the destination as
/// it was.
pub(super) struct StagedOutput {
    dst: PathBuf,
    staging: PathBuf,
}

impl StagedOutput {
    /// Check that `dst` may be written for a conversion of `src`, and create
    /// the staging directory. `replace` allows an existing `dst`.
    pub(super) fn begin(src: &Path, dst: &Path, replace: bool) -> Result<Self, VindexError> {
        refuse_overlap(src, dst)?;
        if exists(dst) && !replace {
            return Err(VindexError::Parse(format!(
                "output dir {} exists (use force=true to overwrite)",
                dst.display()
            )));
        }
        let staging = sibling(dst, STAGING_SUFFIX)?;
        refuse_overlap(src, &staging)?;
        remove(&staging)?;
        std::fs::create_dir_all(&staging)
            .map_err(|e| VindexError::Parse(format!("create staging dir: {e}")))?;
        Ok(Self {
            dst: dst.to_path_buf(),
            staging,
        })
    }

    /// Where the converter writes.
    pub(super) fn dir(&self) -> &Path {
        &self.staging
    }

    /// Link every file of `src` whose name `skip` does not claim. Returns how
    /// many and their total size.
    pub(super) fn link_auxiliary(
        &self,
        src: &Path,
        skip: impl Fn(&str) -> bool,
    ) -> Result<(usize, u64), VindexError> {
        let (mut count, mut bytes) = (0, 0);
        for entry in std::fs::read_dir(src)? {
            let name = entry?.file_name();
            if skip(&name.to_string_lossy()) {
                continue;
            }
            // `fs::metadata`, not `DirEntry::metadata`: a HuggingFace cache
            // snapshot is a directory of symlinks, and the latter reports
            // each as "not a file".
            let path = src.join(&name);
            let meta = std::fs::metadata(&path)
                .map_err(|e| VindexError::Parse(format!("read {}: {e}", path.display())))?;
            if meta.is_file() {
                link_or_copy(&path, &self.staging.join(&name))?;
                count += 1;
                bytes += meta.len();
            }
        }
        Ok((count, bytes))
    }

    /// Open the staged vindex, then move it to the destination. Returns the
    /// FFN backend it reports.
    pub(super) fn promote(self) -> Result<String, VindexError> {
        let backend = VectorIndex::load_vindex(&self.staging, &mut SilentLoadCallbacks)
            .map_err(|e| {
                VindexError::Parse(format!(
                    "the converted vindex does not load, so {} was not written: {e}",
                    self.dst.display()
                ))
            })?
            .describe_ffn_backend();

        swap_in(&self.staging, &self.dst)?;
        Ok(backend)
    }
}

/// Move `staging` to `dst`, putting a previous `dst` back if that fails.
fn swap_in(staging: &Path, dst: &Path) -> Result<(), VindexError> {
    let replaced = sibling(dst, REPLACED_SUFFIX)?;
    let had_previous = exists(dst);
    if had_previous {
        remove(&replaced)?;
        std::fs::rename(dst, &replaced)?;
    }
    if let Err(e) = std::fs::rename(staging, dst) {
        if had_previous {
            std::fs::rename(&replaced, dst)?;
        }
        return Err(VindexError::Parse(format!(
            "atomic rename {} → {}: {e}",
            staging.display(),
            dst.display(),
        )));
    }
    remove(&replaced)
}

impl Drop for StagedOutput {
    fn drop(&mut self) {
        // Gone already when promoted. Failing to clean up must not hide the
        // error that brought us here; the next run clears it.
        let _ = remove(&self.staging);
    }
}

/// `<dst><suffix>`, beside `dst`.
fn sibling(dst: &Path, suffix: &str) -> Result<PathBuf, VindexError> {
    let mut name = dst
        .file_name()
        .ok_or_else(|| VindexError::UnsafeOutputDestination {
            out: dst.to_path_buf(),
            reason: "it has no directory name; name the output directory".into(),
        })?
        .to_os_string();
    name.push(suffix);
    Ok(dst.with_file_name(name))
}

/// Whether the name is taken, by a dangling symlink included.
fn exists(path: &Path) -> bool {
    path.symlink_metadata().is_ok()
}

/// Remove a directory tree, a file, or a symlink (never its target).
fn remove(path: &Path) -> Result<(), VindexError> {
    let Ok(meta) = path.symlink_metadata() else {
        return Ok(());
    };
    if meta.is_dir() {
        std::fs::remove_dir_all(path)
    } else {
        std::fs::remove_file(path)
    }
    .map_err(|e| VindexError::Parse(format!("remove {}: {e}", path.display())))
}

/// Hard-link `src` to `dst`, copying when the filesystem will not link. The
/// link is made to the real file: linking a symlink itself would copy a
/// relative target that means something else in `dst`'s directory.
pub(super) fn link_or_copy(src: &Path, dst: &Path) -> Result<(), VindexError> {
    remove(dst)?;
    let real = src
        .canonicalize()
        .map_err(|e| VindexError::Parse(format!("resolve {}: {e}", src.display())))?;
    if std::fs::hard_link(&real, dst).is_err() {
        std::fs::copy(&real, dst).map_err(|e| {
            VindexError::Parse(format!(
                "copy fallback {} → {}: {e}",
                src.display(),
                dst.display()
            ))
        })?;
    }
    Ok(())
}

#[cfg(test)]
mod tests;
