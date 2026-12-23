//! Refusing an output that shares a directory tree with its source.

use std::path::Path;

use crate::error::VindexError;
use crate::format::fresh_output::check_fresh_destination;

/// Refuse `out` when it is `source`, contains it, or sits inside it, with
/// symlinks resolved.
///
/// Unlike [`check_fresh_destination`] this accepts an `out` that already has
/// contents, for the callers that may write there: a resumed extraction, and
/// a conversion asked to replace its previous output.
pub(crate) fn refuse_overlap(source: &Path, out: &Path) -> Result<(), VindexError> {
    if !out.exists() {
        // Nothing to accept, so the strict check applies as it stands; it
        // also resolves a path whose parents do not exist yet.
        return check_fresh_destination(source, out);
    }
    let source_real = source.canonicalize()?;
    let out_real = out.canonicalize()?;
    let relation = if out_real == source_real {
        "is"
    } else if source_real.starts_with(&out_real) {
        "contains"
    } else if out_real.starts_with(&source_real) {
        "is inside"
    } else {
        return Ok(());
    };
    Err(VindexError::UnsafeOutputDestination {
        out: out.to_path_buf(),
        reason: format!(
            "it {relation} the source ({}); choose an output outside it",
            source_real.display()
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_overlap_is_refused_and_a_sibling_with_contents_is_not() {
        let tmp = tempfile::tempdir().unwrap();
        let source = tmp.path().join("source");
        let inside = source.join("inside");
        let sibling = tmp.path().join("sibling");
        for dir in [&inside, &sibling] {
            std::fs::create_dir_all(dir).unwrap();
            std::fs::write(dir.join("file"), b"x").unwrap();
        }
        for out in [source.as_path(), tmp.path(), inside.as_path()] {
            let err = refuse_overlap(&source, out).unwrap_err();
            assert!(err.to_string().contains("the source"), "{err}");
        }
        refuse_overlap(&source, &sibling).unwrap();
        refuse_overlap(&source, &tmp.path().join("absent")).unwrap();
        assert!(refuse_overlap(&source, &source.join("absent")).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn a_symlink_to_the_source_is_still_the_source() {
        let tmp = tempfile::tempdir().unwrap();
        let source = tmp.path().join("source");
        std::fs::create_dir_all(&source).unwrap();
        let alias = tmp.path().join("alias");
        std::os::unix::fs::symlink(&source, &alias).unwrap();
        assert!(refuse_overlap(&source, &alias).is_err());
    }
}
