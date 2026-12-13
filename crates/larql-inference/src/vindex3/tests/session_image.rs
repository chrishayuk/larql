//! A session hands its prepared image and backend to a reader that runs after its steps (LQL's logit lens and
//! head decomposition), so the reader uses the exit and projections the steps used.

use super::*;

#[test]
fn a_session_hands_out_the_image_and_backend_it_steps_with() {
    let container = container_with(miniature_glimmer);
    let runtime =
        Vindex3Runtime::open(container.path(), COMPONENT, ReferenceBackend::new()).unwrap();
    let mut session = runtime.session(&row(runtime.plan())).unwrap();
    let logits = session.prefill(&[1, 2]).unwrap();
    assert!(std::ptr::eq(session.backend(), runtime.backend()));
    let hidden = session.operands().hidden();
    let head = session
        .operands()
        .head_logits(session.backend(), &vec![0.0; hidden])
        .unwrap()
        .unwrap();
    assert_eq!(head.len(), logits.len());
}
