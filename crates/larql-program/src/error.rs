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
    /// A step was refused for a named cause. The state is what it was before.
    Outcome { cause: Cause, detail: String },
}

/// Why a state write refused its step. The names follow the execution
/// contract's outcomes (R25), so a mixed program can compare them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cause {
    /// An index outside the region, or values of another shape.
    OutsideDomain,
    /// A row named twice under the `refuse` policy.
    NamedTwice,
    /// An invocation's program reported no result (reserved).
    Undefined,
    /// An invocation failed in its executor.
    Failed,
    /// An invocation succeeded with a result outside `i64`.
    Unrepresentable,
}

impl Cause {
    pub fn name(self) -> &'static str {
        match self {
            Self::OutsideDomain => "outside domain",
            Self::NamedTwice => "named twice",
            Self::Undefined => "undefined",
            Self::Failed => "failed",
            Self::Unrepresentable => "unrepresentable",
        }
    }
}

pub type Result<T> = std::result::Result<T, ProgramError>;

impl ProgramError {
    /// The same error, with where it happened in front.
    pub(crate) fn at(self, place: &str) -> Self {
        match self {
            Self::Refused(m) => Self::Refused(format!("{place}: {m}")),
            Self::Step(m) => Self::Step(format!("{place}: {m}")),
            Self::Limit(m) => Self::Limit(format!("{place}: {m}")),
            Self::Outcome { cause, detail } => Self::Outcome {
                cause,
                detail: format!("{place}: {detail}"),
            },
        }
    }

    /// The contract's name for why a step was refused: a named cause, or
    /// `exhausted` for a spent budget or limit. `None` for other errors.
    pub fn cause(&self) -> Option<&'static str> {
        match self {
            Self::Outcome { cause, .. } => Some(cause.name()),
            Self::Limit(_) => Some("exhausted"),
            _ => None,
        }
    }
}

pub(crate) fn outcome<T>(cause: Cause, detail: impl Into<String>) -> Result<T> {
    Err(ProgramError::Outcome {
        cause,
        detail: detail.into(),
    })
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
            Self::Outcome { cause, detail } => {
                write!(f, "program step refused, {}: {detail}", cause.name())
            }
        }
    }
}

impl std::error::Error for ProgramError {}
