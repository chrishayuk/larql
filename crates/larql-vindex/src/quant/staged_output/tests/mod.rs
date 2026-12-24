use super::*;

const FILE: &str = "payload.bin";
const BYTES: &[u8] = b"the user's bytes";

fn dir_with_file(root: &Path, name: &str) -> PathBuf {
    let dir = root.join(name);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join(FILE), BYTES).unwrap();
    dir
}

fn holds_payload(dir: &Path) -> bool {
    std::fs::read(dir.join(FILE)).is_ok_and(|b| b == BYTES)
}

#[test]
fn the_source_is_refused_as_output_and_untouched() {
    let tmp = tempfile::tempdir().unwrap();
    let src = dir_with_file(tmp.path(), "src");
    let inside = src.join("out");
    for dst in [src.as_path(), tmp.path(), inside.as_path()] {
        let err = StagedOutput::begin(&src, dst, true).err().unwrap();
        assert!(err.to_string().contains("source"), "{err}");
    }
    assert!(holds_payload(&src));
}

/// The staging name is derived, so it can be the source when `dst` is not.
#[test]
fn a_source_at_the_staging_path_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let src = dir_with_file(tmp.path(), "out.tmp");
    assert!(StagedOutput::begin(&src, &tmp.path().join("out"), true).is_err());
    assert!(holds_payload(&src));
}

#[test]
fn an_abandoned_or_unloadable_conversion_keeps_the_previous_output() {
    let tmp = tempfile::tempdir().unwrap();
    let src = dir_with_file(tmp.path(), "src");
    let dst = dir_with_file(tmp.path(), "dst");
    assert!(StagedOutput::begin(&src, &dst, false).is_err());

    let abandoned = StagedOutput::begin(&src, &dst, true).unwrap();
    let staging = abandoned.dir().to_path_buf();
    std::fs::write(staging.join("partial"), b"x").unwrap();
    drop(abandoned);
    assert!(!staging.exists() && holds_payload(&dst));

    // An empty directory is not a vindex.
    let unloadable = StagedOutput::begin(&src, &dst, true).unwrap();
    let err = unloadable.promote().unwrap_err();
    assert!(err.to_string().contains("does not load"), "{err}");
    assert!(!staging.exists() && holds_payload(&dst));
}

#[test]
fn an_output_without_a_name_is_refused() {
    assert!(sibling(Path::new("/"), STAGING_SUFFIX).is_err());
}

/// A HuggingFace snapshot directory: every file a symlink into `blobs/`.
#[cfg(unix)]
#[test]
fn symlinked_auxiliary_files_are_linked_by_content() {
    let tmp = tempfile::tempdir().unwrap();
    let blobs = dir_with_file(tmp.path(), "blobs");
    let src = tmp.path().join("snapshot");
    std::fs::create_dir_all(src.join("subdir")).unwrap();
    std::os::unix::fs::symlink(Path::new("../blobs").join(FILE), src.join(FILE)).unwrap();
    std::fs::write(src.join("claimed"), b"x").unwrap();

    let out = StagedOutput::begin(&src, &tmp.path().join("nested/dst"), false).unwrap();
    let (count, bytes) = out.link_auxiliary(&src, |name| name == "claimed").unwrap();
    assert_eq!((count, bytes), (1, BYTES.len() as u64));
    let linked = out.dir().join(FILE);
    assert!(linked.symlink_metadata().unwrap().is_file());
    assert_eq!(std::fs::read(&linked).unwrap(), BYTES);
    assert!(holds_payload(&blobs));

    std::os::unix::fs::symlink("nowhere", src.join("dangling")).unwrap();
    assert!(out.link_auxiliary(&src, |_| false).is_err());
}

#[cfg(unix)]
#[test]
fn removing_a_symlink_leaves_its_target() {
    let tmp = tempfile::tempdir().unwrap();
    let target = dir_with_file(tmp.path(), "target");
    let link = tmp.path().join("link");
    std::os::unix::fs::symlink(&target, &link).unwrap();
    remove(&link).unwrap();
    assert!(!exists(&link) && holds_payload(&target));
}

#[test]
fn a_failed_swap_puts_the_previous_output_back() {
    let tmp = tempfile::tempdir().unwrap();
    let dst = dir_with_file(tmp.path(), "dst");
    let absent = tmp.path().join("absent");
    let err = swap_in(&absent, &dst).unwrap_err();
    assert!(err.to_string().contains("rename"), "{err}");
    assert!(holds_payload(&dst));
    assert!(!exists(&sibling(&dst, REPLACED_SUFFIX).unwrap()));

    // With nothing there before, a failure leaves nothing behind.
    let fresh = tmp.path().join("fresh");
    assert!(swap_in(&absent, &fresh).is_err());
    assert!(!exists(&fresh));
}

#[test]
fn a_file_that_cannot_be_placed_or_read_is_an_error() {
    let tmp = tempfile::tempdir().unwrap();
    let src = dir_with_file(tmp.path(), "src").join(FILE);
    let nowhere = tmp.path().join("absent").join(FILE);
    assert!(link_or_copy(&src, &nowhere).is_err());
    assert!(link_or_copy(&nowhere, &tmp.path().join("copy")).is_err());

    // A regular file where the output's parent directory should be.
    let under_a_file = src.join("dst");
    let other = dir_with_file(tmp.path(), "other");
    assert!(StagedOutput::begin(&other, &under_a_file, false).is_err());
}
