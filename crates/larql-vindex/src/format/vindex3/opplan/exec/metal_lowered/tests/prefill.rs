//! A prompt whose only read result is its last position runs the output
//! head once, and nothing the caller can read afterwards changes.
//!
//! The control steps every prompt token, head included. Comparisons are of
//! bits: the prompt's logits, then the logits of each later step, which
//! read the K/V both prompts left behind.

use larql_compute_metal::MetalBackend;

use super::super::LoweredSession;
use crate::format::vindex3::encode::encode_system;
use crate::format::vindex3::fixtures::dense_f32_model;
use crate::format::vindex3::inspect::inspect_container;
use crate::format::vindex3::opplan::exec::backend::{WeightFormat, WeightFormats};
use crate::format::vindex3::opplan::exec::operands::OperandStore;
use crate::format::vindex3::opplan::plan_component_ops;

const PROMPT: [u32; 5] = [1, 3, 2, 4, 1];
const FOLLOW_ON: [u32; 3] = [2, 1, 3];
const CAPACITY: usize = 16;

/// Hand `body` a fresh session over the dense fixture.
fn with_session(body: impl FnOnce(&mut LoweredSession<'_>)) {
    let source = tempfile::tempdir().unwrap();
    dense_f32_model(source.path());
    let inventory = larql_models::inventory::build_inventory(source.path()).unwrap();
    let container = tempfile::tempdir().unwrap();
    encode_system(&[("target".to_string(), inventory)], container.path()).unwrap();
    let inspection = inspect_container(container.path(), false).unwrap();
    let outcome = plan_component_ops(&inspection, container.path(), "target").unwrap();
    let plan = outcome.plan.unwrap();
    let store = OperandStore::open(container.path(), &inspection).unwrap();
    let gpu = MetalBackend::new().expect("a Metal device and its shaders");
    let formats = WeightFormats::uniform(WeightFormat::F16);
    let mut keep = Vec::new();
    let mut session =
        LoweredSession::new(&gpu, &plan, &store, formats, CAPACITY, &mut keep).unwrap();
    body(&mut session);
}

fn logit_bits(session: &LoweredSession<'_>) -> Vec<u32> {
    let logits = session.last_logits().expect("the fixture has a head");
    logits.iter().map(|v| v.to_bits()).collect()
}

/// The id and logits after the prompt, then after each following token.
fn run(session: &mut LoweredSession<'_>, every_head: bool) -> Vec<(Option<u32>, Vec<u32>)> {
    let id = if every_head {
        PROMPT.iter().map(|&t| session.step(t).unwrap()).last()
    } else {
        Some(session.prefill(&PROMPT).unwrap())
    };
    let mut seen = vec![(id.unwrap(), logit_bits(session))];
    for token in FOLLOW_ON {
        let id = session.step(token).unwrap();
        seen.push((id, logit_bits(session)));
    }
    seen
}

#[test]
fn the_prompt_runs_one_head_and_changes_nothing_read_later() {
    with_session(|session| {
        let control = run(session, true);
        assert!(control.iter().all(|(id, _)| id.is_some()));
        session.reset();
        assert_eq!(run(session, false), control);
        // Positions the prompt skipped are read again when replayed.
        session.reset();
        assert_eq!(run(session, true), control);
    });
}

#[test]
fn a_prompt_position_encodes_no_head() {
    with_session(|session| {
        session.first_read_position = 1;
        assert_eq!(session.step(PROMPT[0]).unwrap(), None);
        assert!(session.step(PROMPT[1]).unwrap().is_some());
    });
}

#[test]
fn an_empty_prompt_steps_nothing() {
    with_session(|session| {
        assert_eq!(session.prefill(&[]).unwrap(), None);
        assert!(session.step(PROMPT[0]).unwrap().is_some());
    });
}
