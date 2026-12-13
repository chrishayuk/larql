//! **Experimental** (QLM-VINDEX-002). A model's computation declared as data:
//! typed operations, named pure definitions, state regions and entry points.
//!
//! Three layers, each usable without the next:
//!
//! - [`ir`]: what a program says. Unknown fields and operations do not parse.
//! - [`admit`]: every name, shape and type derived before anything runs.
//!   [`Admitted`] is the only thing the runtime accepts.
//! - [`run`]: the reference runtime, one statement at a time, within a budget
//!   the caller supplies. [`kernel`] lets a caller run a definition another
//!   way, chosen by what the definition means.
//!
//! This is not a tensor framework. The vocabulary is closed, definitions are
//! acyclic, and there is no control flow.

pub mod admit;
pub mod capability;
pub mod continuation;
pub mod error;
pub mod identity;
pub mod ir;
pub mod kernel;
pub mod run;
pub mod tensor;

pub use admit::{admit, Admitted, Limits};
pub use capability::{
    CallBudget, CallLimits, CallOutcome, Capabilities, InvocationRecord, Receipt, Signature,
};
pub use error::{Cause, ProgramError};
pub use run::{Budget, Machine, WriteRecord};
pub use tensor::{Data, Tensor, Value};
