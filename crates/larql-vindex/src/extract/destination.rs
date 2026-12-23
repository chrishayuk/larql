//! Where an extraction may write.
//!
//! An extraction writes its files in place rather than staging them, so the
//! destination is judged before any writer runs: absent, an empty directory,
//! or the directory of an extraction that was interrupted — recognised by the
//! checkpoint only an unfinished extraction leaves behind.

use std::path::Path;

use super::checkpoint::CHECKPOINT_FILE;
use crate::error::VindexError;
use crate::format::fresh_output::{check_empty_destination, check_fresh_destination};
use crate::output_overlap::refuse_overlap;

/// Refuse `out` unless an extraction from `source` may write there.
///
/// `source` may be a hub id: a path that names nothing here constrains
/// nothing, and the destination is judged on its own.
pub fn check_extract_destination(source: &Path, out: &Path) -> Result<(), VindexError> {
    let interrupted = out.join(CHECKPOINT_FILE).is_file();
    match (source.exists(), interrupted) {
        (true, false) => check_fresh_destination(source, out),
        (false, false) => check_empty_destination(out),
        (true, true) => refuse_overlap(source, out),
        (false, true) => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_finished_directory_is_refused_and_an_interrupted_one_is_not() {
        let tmp = tempfile::tempdir().unwrap();
        let (source, out) = (tmp.path().join("model"), tmp.path().join("out"));
        std::fs::create_dir_all(&source).unwrap();
        check_extract_destination(&source, &out).unwrap();
        std::fs::create_dir_all(&out).unwrap();
        check_extract_destination(&source, &out).unwrap();

        std::fs::write(out.join("gate_vectors.bin"), b"weights").unwrap();
        for source in [source.as_path(), Path::new("org/hub-id")] {
            let err = check_extract_destination(source, &out).unwrap_err();
            assert!(err.to_string().contains("not empty"), "{err}");
        }

        std::fs::write(out.join(CHECKPOINT_FILE), b"{}").unwrap();
        for source in [source.as_path(), Path::new("org/hub-id")] {
            check_extract_destination(source, &out).unwrap();
        }
    }

    #[test]
    fn a_checkpoint_does_not_admit_writing_into_the_source() {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(tmp.path().join(CHECKPOINT_FILE), b"{}").unwrap();
        let err = check_extract_destination(tmp.path(), tmp.path()).unwrap_err();
        assert!(err.to_string().contains("source"), "{err}");
    }
}
