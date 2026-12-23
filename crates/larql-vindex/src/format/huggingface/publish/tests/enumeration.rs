//! Which files a publish names, and in what order they are committed.

use super::*;

#[test]
fn enumerate_files_root_and_subdir() {
    let dir = tempfile::tempdir().unwrap();
    // Root files.
    fs::write(dir.path().join("index.json"), "{}").unwrap();
    fs::write(dir.path().join("gate_vectors.bin"), b"x").unwrap();
    // Subdirectory.
    fs::create_dir_all(dir.path().join("layers")).unwrap();
    fs::write(dir.path().join("layers/layer_00.weights"), b"y").unwrap();
    fs::write(dir.path().join("layers/layer_01.weights"), b"z").unwrap();

    let files = enumerate_publishable_files(dir.path()).unwrap();
    let names: Vec<&str> = files.iter().map(|(_, n)| n.as_str()).collect();

    // Sorted by repo path so the commit order is stable, and the index
    // last: it is what makes the files before it a vindex.
    assert_eq!(
        names,
        vec![
            "gate_vectors.bin",
            "layers/layer_00.weights",
            "layers/layer_01.weights",
            "index.json",
        ]
    );
    // Subdir paths use forward slashes regardless of platform.
    assert!(files.iter().any(|(_, n)| n.contains('/')));
}

#[test]
fn enumerate_files_skips_nested_subdirs() {
    // Only immediate subdirectories are walked. Files in `a/b/foo`
    // must not appear — HF dataset layouts are at most two levels.
    let dir = tempfile::tempdir().unwrap();
    fs::create_dir_all(dir.path().join("a/b")).unwrap();
    fs::write(dir.path().join("a/b/foo.bin"), b"deep").unwrap();
    fs::write(dir.path().join("a/top.bin"), b"shallow").unwrap();

    let files = enumerate_publishable_files(dir.path()).unwrap();
    let names: Vec<&str> = files.iter().map(|(_, n)| n.as_str()).collect();

    assert_eq!(names, vec!["a/top.bin"]);
}

/// Pruning deletes from the Hub whatever the list does not name, so a
/// directory that cannot be read must stop the publish.
#[cfg(unix)]
#[test]
fn enumerate_files_refuses_an_unreadable_subdirectory() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let sealed = dir.path().join("segments");
    fs::create_dir(&sealed).unwrap();
    fs::set_permissions(&sealed, fs::Permissions::from_mode(0o000)).unwrap();
    // Root reads it anyway; there is nothing to test then.
    let readable = fs::read_dir(&sealed).is_ok();
    let outcome = enumerate_publishable_files(dir.path());
    fs::set_permissions(&sealed, fs::Permissions::from_mode(0o755)).unwrap();
    if !readable {
        let err = outcome.expect_err("the subdirectory's files would be pruned");
        assert!(err.to_string().contains("segments"), "{err}");
    }
}

#[test]
fn enumerate_files_empty_dir_returns_empty_vec() {
    let dir = tempfile::tempdir().unwrap();
    let files = enumerate_publishable_files(dir.path()).unwrap();
    assert!(files.is_empty());
}
