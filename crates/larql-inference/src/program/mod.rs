//! **Experimental** (QLM-VINDEX-002): running a declared program, index
//! version 5. Beside [`vindex3`](crate::vindex3), not inside it: no layer
//! plan and no tensor backend take part.
//!
//! ```text
//! choose / generate           ← f64 scores, or f32, never one as the other
//!        │
//!   ProgramSession            ← begin, prefill, step, position, save, resume
//!        │
//!   larql_program::Machine    ← the reference runtime, and its kernels
//! ```
//!
//! [`LogitsSession`](crate::vindex3::LogitsSession) carries f32. A program
//! that computes in f32 can be driven through it unchanged
//! ([`F32Session::lossless`]). One that computes in f64 cannot, unless the
//! caller asks for the loss by name ([`F32Session::narrowing`]).

mod choose;
mod f32_session;
mod session;

pub use choose::{generate, Choose, Generated, Rule};
pub use f32_session::F32Session;
pub use session::{ProgramModel, ProgramSession, Scores};

/// A refusal in this module's words.
fn refuse(message: impl std::fmt::Display) -> crate::error::InferenceError {
    crate::error::InferenceError::Parse(format!("program session: {message}"))
}

#[cfg(test)]
mod tests;
