//! One sequence through a declared program.

use std::collections::BTreeMap;
use std::path::Path;

use larql_vindex::format::program::runtime::{
    continuation,
    ir::DType,
    kernel::{Kernels, Ran},
    Budget, Data, Limits, Machine, Value,
};
use larql_vindex::format::program::ProgramContainer;

use super::refuse;
use crate::error::InferenceError;

/// The scores of every id, in the type the program computed them in.
#[derive(Clone, Debug, PartialEq)]
pub enum Scores {
    F64(Vec<f64>),
    F32(Vec<f32>),
}

impl Scores {
    fn of(value: &Value) -> Result<Self, InferenceError> {
        match &value.data {
            Data::F64(v) => Ok(Self::F64(v.clone())),
            Data::F32(v) => Ok(Self::F32(v.clone())),
            Data::I64(_) => Err(refuse("the program returns integers, not scores")),
        }
    }
    pub fn len(&self) -> usize {
        match self {
            Self::F64(v) => v.len(),
            Self::F32(v) => v.len(),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// An opened container, its operands in memory and the kernels it may use.
pub struct ProgramModel {
    container: ProgramContainer,
    operands: BTreeMap<String, Value>,
    kernels: Kernels,
    /// Which of the program's results are the scores, and their type.
    scores: (usize, DType),
}

impl ProgramModel {
    /// Open and check `root`. `scores` is the name of the result to choose
    /// from: a program may return several.
    pub fn open(
        root: &Path,
        limits: Limits,
        scores: &str,
        kernels: Kernels,
    ) -> Result<Self, InferenceError> {
        let container = ProgramContainer::open(root, limits)?;
        container.verify()?;
        let operands = container.operands()?;
        let entries = &container.admitted().program().entries;
        let returns = &entries["step"].returns;
        let Some(at) = returns.iter().position(|r| r == scores) else {
            return Err(refuse(format!(
                "the program returns {returns:?}, not {scores:?}"
            )));
        };
        // every entry returns the same types in the same order: admission
        let dtype = container.admitted().report().values[&format!("step:{scores}")].dtype;
        if dtype == DType::I64 {
            return Err(refuse(format!("{scores} are integers, not scores")));
        }
        Ok(Self {
            container,
            operands,
            kernels,
            scores: (at, dtype),
        })
    }

    pub fn container(&self) -> &ProgramContainer {
        &self.container
    }
    pub fn scores_dtype(&self) -> DType {
        self.scores.1
    }

    /// A new sequence. A program that predicts before any input does so now.
    pub fn session(&self, budget: Budget) -> Result<ProgramSession<'_>, InferenceError> {
        let admitted = self.container.admitted();
        let mut machine =
            Machine::new(admitted, self.operands.clone(), &self.kernels, budget).map_err(refuse)?;
        let mut first = None;
        if admitted.program().entries.contains_key("begin") {
            let out = machine.feed(None).map_err(refuse)?;
            first = Some(Scores::of(&out[self.scores.0])?);
        }
        Ok(ProgramSession {
            model: self,
            machine,
            first,
        })
    }
}

/// State is per sequence; everything else is shared with the model.
pub struct ProgramSession<'a> {
    model: &'a ProgramModel,
    machine: Machine<'a>,
    first: Option<Scores>,
}

impl ProgramSession<'_> {
    /// The scores before any token, if the program predicts them.
    pub fn before_any_token(&self) -> Option<&Scores> {
        self.first.as_ref()
    }

    /// Consume one token and score the next. A failure changes nothing.
    pub fn step(&mut self, token: u32) -> Result<Scores, InferenceError> {
        let out = self.machine.feed(Some(token as usize)).map_err(refuse)?;
        Scores::of(&out[self.model.scores.0])
    }

    /// Consume `tokens`, or none of them, and score what follows the last.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Scores, InferenceError> {
        let (state, steps) = (self.machine.state().clone(), self.machine.steps());
        let mut last = None;
        for &token in tokens {
            match self.step(token) {
                Ok(scores) => last = Some(scores),
                Err(e) => {
                    self.machine.restore(state, steps).map_err(refuse)?;
                    return Err(e);
                }
            }
        }
        last.ok_or_else(|| refuse("prefill needs at least one token"))
    }

    /// Tokens consumed.
    pub fn position(&self) -> usize {
        self.machine.steps() - usize::from(self.first.is_some())
    }

    /// Values of the last step, by the names the program declares.
    pub fn observed(&self) -> &BTreeMap<String, Value> {
        self.machine.observed()
    }

    /// Which definitions ran on which kernel, and why the others did not.
    pub fn ran(&self) -> &BTreeMap<String, BTreeMap<Ran, usize>> {
        self.machine.ran()
    }

    pub fn save(&self) -> Vec<u8> {
        continuation::save(&self.machine, self.model.container.model_id())
    }

    /// Continue a saved sequence of this exact model. A refusal changes
    /// nothing.
    pub fn resume(&mut self, saved: &[u8]) -> Result<(), InferenceError> {
        continuation::load(&mut self.machine, self.model.container.model_id(), saved)
            .map_err(refuse)
    }
}
