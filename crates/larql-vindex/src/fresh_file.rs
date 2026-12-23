//! Creating output files that never write *through* an existing name.
//!
//! `COMPILE … INTO VINDEX` and the quantisers hard-link untouched files from
//! one vindex into another, so a file name inside a vindex directory may be
//! a second name for another vindex's bytes. `File::create` truncates in
//! place, and truncating one name of a hard link empties every other one.
//!
//! These helpers unlink the destination name first, so the write always lands
//! in a new file: another vindex sharing the old bytes keeps them, and so does
//! a process that still has the old file mapped. A symbolic link is replaced,
//! not followed.

use std::fs::File;
use std::io::{ErrorKind, Result};
use std::path::{Path, PathBuf};

/// Suffix of the sibling that [`copy`] fills before renaming it into place.
const COPY_SUFFIX: &str = ".copy.tmp";

/// Create `path` as a new, empty file, dropping whatever name was there.
pub(crate) fn create(path: &Path) -> Result<File> {
    remove(path)?;
    File::create(path)
}

/// Write `bytes` to `path` as a new file.
pub(crate) fn write(path: &Path, bytes: impl AsRef<[u8]>) -> Result<()> {
    remove(path)?;
    std::fs::write(path, bytes)
}

/// Copy `src` to `dst` as a new file. The copy is completed beside `dst` and
/// renamed over it, so `src` survives even when both names are one file.
pub(crate) fn copy(src: &Path, dst: &Path) -> Result<()> {
    let mut staged = dst.as_os_str().to_os_string();
    staged.push(COPY_SUFFIX);
    let staged = PathBuf::from(staged);
    remove(&staged)?;
    std::fs::copy(src, &staged)?;
    std::fs::rename(&staged, dst)
}

/// Drop the name `path`, if it is there. Other links to the file keep it.
pub(crate) fn remove(path: &Path) -> Result<()> {
    match std::fs::remove_file(path) {
        Err(e) if e.kind() != ErrorKind::NotFound => Err(e),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    const OLD: &[u8] = b"bytes the base vindex still needs";
    const NEW: &[u8] = b"new";

    /// A directory holding `base` and a second hard-linked name for it.
    fn linked() -> (tempfile::TempDir, PathBuf, PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        let (base, out) = (dir.path().join("base"), dir.path().join("out"));
        std::fs::write(&base, OLD).unwrap();
        std::fs::hard_link(&base, &out).unwrap();
        (dir, base, out)
    }

    #[test]
    fn create_leaves_the_other_name_of_a_hard_link_intact() {
        let (_dir, base, out) = linked();
        create(&out).unwrap().write_all(NEW).unwrap();
        assert_eq!(std::fs::read(&base).unwrap(), OLD);
        assert_eq!(std::fs::read(&out).unwrap(), NEW);
    }

    #[test]
    fn write_leaves_the_other_name_of_a_hard_link_intact() {
        let (_dir, base, out) = linked();
        write(&out, NEW).unwrap();
        assert_eq!(std::fs::read(&base).unwrap(), OLD);
        assert_eq!(std::fs::read(&out).unwrap(), NEW);
    }

    #[test]
    fn copy_replaces_a_link_and_survives_copying_a_file_onto_itself() {
        let (dir, base, out) = linked();
        let src = dir.path().join("src");
        std::fs::write(&src, NEW).unwrap();
        copy(&src, &out).unwrap();
        assert_eq!(std::fs::read(&base).unwrap(), OLD);
        assert_eq!(std::fs::read(&out).unwrap(), NEW);

        copy(&base, &base).unwrap();
        assert_eq!(std::fs::read(&base).unwrap(), OLD);
    }

    #[test]
    fn a_missing_destination_is_simply_created_and_a_directory_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("fresh");
        write(&path, NEW).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), NEW);
        assert!(create(dir.path()).is_err());
    }
}
