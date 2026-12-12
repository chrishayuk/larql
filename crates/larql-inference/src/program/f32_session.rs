//! A program behind the f32 interface everything else uses.

use super::{refuse, ProgramModel, ProgramSession, Scores};
use crate::error::InferenceError;
use crate::vindex3::LogitsSession;
use larql_vindex::format::program::runtime::{ir::DType, Budget};

pub struct F32Session<'a> {
    inner: ProgramSession<'a>,
    narrow: bool,
}

impl<'a> F32Session<'a> {
    /// For a program whose scores are f32 already. Any other is refused.
    pub fn lossless(model: &'a ProgramModel, budget: Budget) -> Result<Self, InferenceError> {
        match model.scores_dtype() {
            DType::F32 => Ok(Self {
                inner: model.session(budget)?,
                narrow: false,
            }),
            other => Err(refuse(format!(
                "its scores are {other:?} and this interface carries F32. Use ProgramSession to \
                 keep them, or F32Session::narrowing to round them"
            ))),
        }
    }

    /// Round f64 scores to f32. Two ids can become equal, so a choice made
    /// from the result may not be the model's.
    pub fn narrowing(model: &'a ProgramModel, budget: Budget) -> Result<Self, InferenceError> {
        Ok(Self {
            inner: model.session(budget)?,
            narrow: true,
        })
    }

    pub fn inner(&self) -> &ProgramSession<'a> {
        &self.inner
    }

    fn scores(&self, scores: Scores) -> Result<Vec<f32>, InferenceError> {
        match scores {
            Scores::F32(v) => Ok(v),
            Scores::F64(v) if self.narrow => Ok(v.iter().map(|&x| x as f32).collect()),
            Scores::F64(_) => Err(refuse("f64 scores at an f32 interface")),
        }
    }
}

impl LogitsSession for F32Session<'_> {
    fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, InferenceError> {
        let scores = self.inner.prefill(tokens)?;
        self.scores(scores)
    }
    fn step(&mut self, token: u32) -> Result<Vec<f32>, InferenceError> {
        let scores = self.inner.step(token)?;
        self.scores(scores)
    }
    fn position(&self) -> usize {
        self.inner.position()
    }
}
