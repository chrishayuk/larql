//! The attention statements' executor (`docs/attention-statements.md`): named prompts and captures held by the
//! session, and the one stepped run that `ATTENTION`, `INDUCTION`, `CAPTURE VALUES/KEYS` and `INFER`'s analysis
//! clauses share. The run is the decode path `larql vindex3 observe` steps (`step_intervened`), with the head
//! records, cache-row capture and cache-row interventions it arms; nothing here computes attention itself.

mod basis;
mod bound;
mod capture;
mod carriers;
mod compare;
mod heads;
mod induction;
mod infer;
mod inspect;
mod lens;
mod names;
mod previous;
mod readers;
mod runner;
mod sites;
mod vectors;

pub(crate) use names::{NamedCapture, NamedPrompt};
