//! What a session reports about how its VINDEX3 container is bound: the tensors manufactured at load and
//! whether prepared weights are kept. Without a VINDEX3 binding neither question has an answer.

use larql_vindex::format::vindex3::fixtures::bf16_container_with_q8_pack;

use crate::executor::{RepresentationSource, Session};

fn bound(resident: Option<u64>, dir: &std::path::Path) -> Session {
    let container = bf16_container_with_q8_pack(dir);
    let mut session = Session::new();
    session.set_resident_memory(resident);
    let stmt = format!(
        "USE \"{}\";",
        container.display().to_string().replace('\\', "\\\\")
    );
    session.execute(&crate::parse(&stmt).unwrap()).unwrap();
    session
}

#[test]
fn an_unbound_session_has_no_quantised_tensors_and_no_residency() {
    let session = Session::new();
    assert_eq!(session.runtime_quantised_tensors(), None);
    assert!(session.residency().is_none());
}

#[test]
fn a_container_bound_under_stored_manufactures_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let session = bound(None, dir.path());
    assert_eq!(
        session.representation_source(),
        RepresentationSource::Stored
    );
    assert_eq!(session.runtime_quantised_tensors(), Some(Vec::new()));
}

#[test]
fn residency_is_reported_only_when_the_session_asked_to_keep_weights() {
    let dir = tempfile::tempdir().unwrap();
    assert!(bound(None, dir.path()).residency().is_none());
    let dir = tempfile::tempdir().unwrap();
    let report = bound(Some(u64::MAX), dir.path())
        .residency()
        .expect("a session that keeps weights reports its residency");
    assert_eq!(
        (report.prepared, report.reused),
        (0, 0),
        "nothing has executed yet"
    );
}
