//! Why a program was refused, or why a step stopped.

use std::fmt;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProgramError {
    /// The program, or what it was given, is not admissible.
    Refused(String),
    /// A step could not be completed. The state is what it was before.
    Step(String),
    /// A declared limit or the caller's budget would be passed.
    Limit(String),
}

pub type Result<T> = std::result::Result<T, ProgramError>;

impl ProgramError {
    /// The same error, with where it happened in front.
    pub(crate) fn at(self, place: &str) -> Self {
        match self {
            Self::Refused(m) => Self::Refused(format!("{place}: {m}")),
            Self::Step(m) => Self::Step(format!("{place}: {m}")),
            Self::Limit(m) => Self::Limit(format!("{place}: {m}")),
        }
    }
}

pub(crate) fn refused<T>(message: impl Into<String>) -> Result<T> {
    Err(ProgramError::Refused(message.into()))
}

pub(crate) fn step<T>(message: impl Into<String>) -> Result<T> {
    Err(ProgramError::Step(message.into()))
}

impl fmt::Display for ProgramError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Refused(m) => write!(f, "program refused: {m}"),
            Self::Step(m) => write!(f, "program step failed: {m}"),
            Self::Limit(m) => write!(f, "program limit: {m}"),
        }
    }
}

impl std::error::Error for ProgramError {}
