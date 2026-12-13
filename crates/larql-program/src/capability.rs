//! **Experimental** (QLM-VINDEX-004). Acquired programs invoked from a
//! declared program, through a host that owns their execution.
//!
//! This crate executes no acquired program and checks no domain. An `invoke`
//! statement names a program and its execution contract by id; the host
//! ([`Capabilities`]) runs it with the contract enforced, and returns a
//! [`Receipt`]. The native facts in a receipt come from the executor and are
//! copied, never made here. What this crate adds is the integration: the
//! step, the statement's path, the typed arguments and the outcome code.
//!
//! Values are `i64` in this form. An acquired program's integers are not
//! bounded; a result outside `i64` is the host's
//! [`CallOutcome::Unrepresentable`], a property of this representation, not a
//! failure of the program. Arbitrary-precision values are a later change of
//! the form, not of the contract.

use crate::error::Result;

/// The shape of a capability under a contract: how many integers in and out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Signature {
    pub inputs: usize,
    pub results: usize,
}

/// The caller's limits for one call. The executor applies, per limit, the
/// smaller of these and the contract's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CallLimits {
    pub steps: u64,
}

/// The caller's budget for invocations: a share per machine step, and a
/// ceiling for the session (from construction or the last reset). There is no
/// default. Steps spent by a step that is later refused stay spent: they were
/// executed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CallBudget {
    pub steps_per_step: u64,
    pub steps_per_session: u64,
}

/// What happened to a call, as the executor reports it, plus
/// `Unrepresentable` from the host.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CallOutcome {
    Success(Vec<i64>),
    /// The contract does not take these inputs; `argument` is the first one
    /// outside.
    OutsideDomain {
        argument: usize,
    },
    /// A limit was reached; which one, as the executor names it.
    Exhausted {
        limit: String,
    },
    /// Reserved by the contract: the program reports no result.
    Undefined,
    Failed {
        error: String,
    },
    /// The program succeeded with a result outside `i64`. Not a QLM outcome.
    Unrepresentable,
}

impl CallOutcome {
    /// The code a declared program sees: 0 success, 1 outside domain,
    /// 2 exhausted, 3 undefined, 4 failed, 5 unrepresentable.
    pub fn code(&self) -> i64 {
        match self {
            Self::Success(_) => 0,
            Self::OutsideDomain { .. } => 1,
            Self::Exhausted { .. } => 2,
            Self::Undefined => 3,
            Self::Failed { .. } => 4,
            Self::Unrepresentable => 5,
        }
    }
    /// The contract's name for the outcome.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Success(_) => "success",
            Self::OutsideDomain { .. } => "outside domain",
            Self::Exhausted { .. } => "exhausted",
            Self::Undefined => "undefined",
            Self::Failed { .. } => "failed",
            Self::Unrepresentable => "unrepresentable",
        }
    }
}

/// One call's receipt, from the host.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Receipt {
    pub program: String,
    pub contract: String,
    pub outcome: CallOutcome,
    /// Steps the contract counts, whether or not they were executed here.
    pub logical_steps: u64,
    /// Steps actually executed (fewer if a result was remembered).
    pub physical_steps: u64,
    /// The executor's own facts, copied verbatim, in its order.
    pub native: Vec<(String, String)>,
}

/// The host that owns acquired programs and their execution.
pub trait Capabilities {
    /// The signature of `program` under `contract`, if the host holds both
    /// and the contract is for that program. Called when a machine is bound.
    fn signature(&self, program: &str, contract: &str) -> Result<Signature>;
    /// Run it, with the contract and `limits` enforced by the executor.
    fn invoke(&self, program: &str, contract: &str, args: &[i64], limits: CallLimits) -> Receipt;
}

/// What the machine adds to a receipt: where and with what it was called.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InvocationRecord {
    /// The machine step (prediction index) it ran in.
    pub step: usize,
    /// The statement's path: `label/` prefixes, then its first name.
    pub path: String,
    pub args: Vec<i64>,
    /// The limits the call was given.
    pub limits: CallLimits,
    /// The code the program saw.
    pub code: i64,
    /// Whether the outcome aborted the step (`"refusal": "abort"`).
    pub aborted: bool,
    pub receipt: Receipt,
}
