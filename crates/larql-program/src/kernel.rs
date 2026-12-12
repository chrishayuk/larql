//! Running a definition another way.
//!
//! A kernel claims a definition by its transitive content id, so an edit at
//! any depth leaves the kernel unused rather than wrong. It may also need
//! things of its operands that the definition does not (sorted keys, for
//! one): it must check them and say no. The definition's body is always there
//! to fall back on, because the body is the meaning.

use std::collections::BTreeMap;

use crate::error::{refused, Result};
use crate::ir::Class;
use crate::tensor::Value;

pub trait Kernel {
    /// The implementation, not the definition: `sorted-scan`.
    fn name(&self) -> &str;
    /// Moves whenever the implementation could give another bit.
    fn revision(&self) -> u32;
    /// The transitive id of the definition this implements.
    fn definition(&self) -> &str;
    /// How it is known to agree with interpreting the body.
    /// [`Class::Exact`] means every bit.
    fn class(&self) -> Class;
    /// Conditions on these inputs beyond the definition's own. `Err` says why
    /// the kernel does not apply, and the body is interpreted.
    fn applies(&self, inputs: &[Value]) -> std::result::Result<(), String>;
    fn run(&self, inputs: &[Value]) -> Result<Vec<Value>>;
}

/// The kernels a caller allows, and how good they must be.
pub struct Kernels {
    by_definition: BTreeMap<String, Box<dyn Kernel>>,
    floor: Class,
}

impl Kernels {
    /// Interpret everything.
    pub fn none() -> Self {
        Self::at_least(Class::Exact)
    }
    /// Accept kernels of this class or better.
    pub fn at_least(floor: Class) -> Self {
        Self {
            by_definition: BTreeMap::new(),
            floor,
        }
    }
    /// Add a kernel. A second one for the same definition is refused: which of
    /// two ran must never depend on order.
    pub fn add(&mut self, kernel: Box<dyn Kernel>) -> Result<()> {
        let id = kernel.definition().to_string();
        if let Some(other) = self.by_definition.get(&id) {
            return refused(format!(
                "{} and {} both implement definition {id}",
                other.name(),
                kernel.name()
            ));
        }
        self.by_definition.insert(id, kernel);
        Ok(())
    }

    /// Choose for one call, and say why.
    pub(crate) fn choose(&self, definition: &str, inputs: &[Value]) -> (Option<&dyn Kernel>, Ran) {
        let Some(kernel) = self.by_definition.get(definition) else {
            return (None, Ran::Interpreted("no kernel".into()));
        };
        let named = format!("{}/{}", kernel.name(), kernel.revision());
        if kernel.class() < self.floor {
            let why = format!("{named} is {:?}, not {:?}", kernel.class(), self.floor);
            return (None, Ran::Interpreted(why));
        }
        match kernel.applies(inputs) {
            Ok(()) => (Some(kernel.as_ref()), Ran::Kernel(named)),
            Err(why) => (None, Ran::Interpreted(format!("{named}: {why}"))),
        }
    }
}

/// How one call of a definition was run.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Ran {
    /// `name/revision`.
    Kernel(String),
    /// And why no kernel ran.
    Interpreted(String),
}
