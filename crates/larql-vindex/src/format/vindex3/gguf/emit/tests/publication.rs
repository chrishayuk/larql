//! What stands at the requested name after an emit.

use super::*;

/// A name the caller asked for always holds a file that verified: a failure
/// leaves the previous one, and nothing beside it.
#[test]
fn an_output_that_does_not_verify_never_takes_the_requested_name() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("model.gguf");
    std::fs::write(&out, b"the last good export").unwrap();
    let plans = vec![LoweredTensorPlan::new(
        "a",
        "output.weight",
        RepresentationKind::F32,
        TYPE_F32,
        vec![3],
        vec![],
        vec![],
        None,
    )
    .unwrap()];
    let mut open = |_: &str| -> std::io::Result<Box<dyn std::io::Read>> {
        Ok(Box::new(std::io::Cursor::new(f32_bytes([1.0, 2.0, 3.0]))))
    };
    let err = emit_verified(&[], &plans, &mut open, &["absent.weight"], &out)
        .expect_err("a required tensor is missing");
    assert!(err.to_string().contains("does not match its plan"), "{err}");
    assert_eq!(std::fs::read(&out).unwrap(), b"the last good export");
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);

    emit_verified(&[], &plans, &mut open, &["output.weight"], &out).unwrap();
    verify_emitted(&out, &[], &plans, &["output.weight"]).unwrap();
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
}
