//! Carrying a file from one container into another without copying it.
//!
//! A hard link shares the source's inode, so the destination IS the
//! source: any later write through the destination's name, a truncating
//! `std::fs::copy` above all, rewrites the source container. That is why
//! there is one helper and why it never writes to a name that exists.

use std::fs::{File, OpenOptions};
use std::io::ErrorKind;
use std::path::Path;

/// Put the bytes of `from` at `to`, which must not exist: hard-linked
/// where the filesystem allows it, copied otherwise.
///
/// - An existing `to` is an error, whatever it is. It may already be a
///   link to `from`, and copying over it would empty both.
/// - `from` is resolved through symlinks first. A Hugging Face cache
///   snapshot holds relative symlinks into its blob store; a hard link to
///   the symlink itself would carry that relative target into a directory
///   where it dangles.
pub(crate) fn link_or_copy_new(from: &Path, to: &Path) -> std::io::Result<()> {
    let real = from.canonicalize()?;
    match std::fs::hard_link(&real, to) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == ErrorKind::AlreadyExists => Err(e),
        // Another filesystem, or one without hard links.
        Err(_) => copy_new(&real, to),
    }
}

/// Copy `from` to a file this call creates. `create_new` makes the
/// existence check and the creation one step, and refuses a symlink.
fn copy_new(from: &Path, to: &Path) -> std::io::Result<()> {
    let mut source = File::open(from)?;
    let mut created = OpenOptions::new().write(true).create_new(true).open(to)?;
    std::io::copy(&mut source, &mut created).map(drop)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_existing_destination_is_refused_and_neither_file_changes() {
        let dir = tempfile::tempdir().unwrap();
        let (from, to) = (dir.path().join("from"), dir.path().join("to"));
        std::fs::write(&from, b"weights").unwrap();
        link_or_copy_new(&from, &to).unwrap();
        for attempt in [link_or_copy_new, copy_new] {
            let err = attempt(&from, &to).unwrap_err();
            assert_eq!(err.kind(), ErrorKind::AlreadyExists);
            assert_eq!(std::fs::read(&from).unwrap(), b"weights");
        }
    }

    #[test]
    fn the_copy_fallback_writes_an_independent_file() {
        let dir = tempfile::tempdir().unwrap();
        let (from, to) = (dir.path().join("from"), dir.path().join("to"));
        std::fs::write(&from, b"weights").unwrap();
        copy_new(&from, &to).unwrap();
        std::fs::write(&to, b"other").unwrap();
        assert_eq!(std::fs::read(&from).unwrap(), b"weights");
    }

    #[cfg(unix)]
    #[test]
    fn a_relative_symlink_is_resolved_before_linking() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("snap/segments")).unwrap();
        std::fs::create_dir(dir.path().join("out")).unwrap();
        std::fs::write(dir.path().join("blob"), b"weights").unwrap();
        let from = dir.path().join("snap/segments/x.bin");
        std::os::unix::fs::symlink("../../blob", &from).unwrap();
        let to = dir.path().join("out/x.bin");
        link_or_copy_new(&from, &to).unwrap();
        assert!(to.symlink_metadata().unwrap().file_type().is_file());
        assert_eq!(std::fs::read(&to).unwrap(), b"weights");
    }
}
