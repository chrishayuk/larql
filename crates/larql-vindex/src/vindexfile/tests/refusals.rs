//! What a build cannot carry is refused by name, before anything runs.

use super::*;

#[test]
fn directives_the_output_cannot_hold_are_refused_by_name() {
    let dir = workspace();
    for (directive, name) in [
        (
            VindexfileDirective::Labels("./labels.json".into()),
            "LABELS ./labels.json",
        ),
        (
            VindexfileDirective::Expose(vec!["browse".into(), "inference".into()]),
            "EXPOSE browse inference",
        ),
    ] {
        let err = plan(dir.path(), vec![from_base(), directive]).unwrap_err();
        assert!(err.contains(name), "{err}");
        assert!(err.contains("Remove the directive"), "{err}");
    }
}

/// Refused before the base is resolved, so before anything is downloaded.
#[test]
fn a_patch_on_huggingface_is_refused_by_name() {
    let dir = workspace();
    let base = VindexfileDirective::From("absent.vindex".into());
    let patch = VindexfileDirective::Patch("hf://owner/patches".into());
    let err = plan(dir.path(), vec![base, patch]).unwrap_err();
    assert!(err.contains("PATCH hf://owner/patches"), "{err}");
    assert!(err.contains("local path"), "{err}");
}

#[test]
fn a_build_needs_exactly_one_base() {
    let dir = workspace();
    let err = plan(dir.path(), vec![]).unwrap_err();
    assert!(err.contains("missing FROM"), "{err}");

    let second = VindexfileDirective::From("other.vindex".into());
    let err = plan(dir.path(), vec![from_base(), second]).unwrap_err();
    assert!(err.contains(BASE) && err.contains("other.vindex"), "{err}");
}

#[test]
fn missing_and_unreadable_inputs_are_errors() {
    let dir = workspace();
    let absent = VindexfileDirective::From("absent.vindex".into());
    let err = plan(dir.path(), vec![absent]).unwrap_err();
    assert!(err.contains("path not found"), "{err}");

    std::fs::write(dir.path().join(PATCH), b"not a patch").unwrap();
    let broken = VindexfileDirective::Patch(PATCH.into());
    assert!(plan(dir.path(), vec![from_base(), broken]).is_err());

    std::fs::write(dir.path().join(BASE).join(KNN_STORE_BIN), b"broken").unwrap();
    assert!(plan(dir.path(), vec![from_base()]).is_err());
}
