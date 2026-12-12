//! **Experimental** (QLM-VINDEX-002): the declared-program form of a VINDEX3
//! container, index version 5.
//!
//! A sibling of [`vindex3`](super::vindex3), not a change to it. Nothing
//! there knows about this form, and [`ContainerGeneration`] does not read
//! version 5: every existing surface refuses such a container as the unknown
//! version it is, until code is written for it here.
//!
//! ```text
//! <root>/
//! ├── index.json            version 5; names every other file and its digest
//! ├── system_graph.json     schema 7; one component, its program and operands' types
//! ├── segments/operands.bin the operands, in the ordinary segment framing
//! └── vocabulary.txt        optional: one token per line
//! ```
//!
//! Version 5 is refused twice over by older readers. Those that check the
//! version refuse it by name. Those that parse `index.json` without checking
//! find none of the fields an ordinary index must have (a residual width and
//! a layer count mean nothing here), so the parse fails.
//!
//! [`ContainerGeneration`]: super::generation::ContainerGeneration

mod graph;
mod index;
mod inspect;
mod open;
mod write;

pub use graph::{ProgramComponent, ProgramGraph, COMPUTATIONAL_PROGRAM};
pub use index::{ProgramIndex, SegmentEntry, VocabularyEntry};
pub use inspect::ProgramInspection;
pub use open::{is_program_container, ProgramContainer};
pub use write::{write_program_container, ProgramSource, Vocabulary};

/// The program itself and its runtime.
pub use larql_program as runtime;

/// `index.json` version of this form, and of nothing else.
pub const PROGRAM_INDEX_VERSION: u32 = 5;
/// Graph schema of this form, and of nothing else.
pub const PROGRAM_GRAPH_SCHEMA: u32 = 7;
/// What the index and the graph both call this form.
pub const PROGRAM_FORM: &str = "declared-program/experimental-1";
/// The one object an experimental container holds.
pub const OPERANDS_OBJECT: &str = "operands";

/// A refusal in this module's words.
fn refuse(message: impl std::fmt::Display) -> crate::VindexError {
    crate::VindexError::Parse(format!("program container: {message}"))
}

#[cfg(test)]
mod tests;
