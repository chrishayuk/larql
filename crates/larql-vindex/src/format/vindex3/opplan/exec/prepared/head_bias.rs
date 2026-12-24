//! The output head's bias, as the executors hold it.
//!
//! Added here and not in the backends: a backend's `output_head` projects,
//! multiplies and softcaps, closure refuses a bias beside either of the
//! last two, and every readout of a prepared image comes through
//! [`super::PreparedOperands`]. So one addition serves the exit, the lens
//! and a gathered head alike.

use super::super::super::OutputOp;
use super::super::operands::OperandSource;
use crate::error::VindexError;

/// One value per vocabulary row (or per gathered row).
#[derive(Debug, Clone)]
pub(in super::super) struct HeadBias(Vec<f32>);

impl HeadBias {
    pub(super) fn load(
        output: &OutputOp,
        store: OperandSource<'_>,
    ) -> Result<Option<Self>, VindexError> {
        let Some(bias) = &output.bias else {
            return Ok(None);
        };
        let values = store.load(bias)?;
        let vocab = output.projection.shape.first().copied().unwrap_or(0);
        if values.len() != vocab {
            return Err(VindexError::Parse(format!(
                "the output head's bias holds {} values for {vocab} logits",
                values.len()
            )));
        }
        Ok(Some(Self(values)))
    }

    /// The gathered rows' share, in their order. `None` when a row is
    /// outside the vocabulary.
    pub(super) fn select(&self, token_ids: &[u32]) -> Option<Self> {
        let rows = token_ids.iter().map(|&t| self.0.get(t as usize).copied());
        rows.collect::<Option<Vec<f32>>>().map(Self)
    }

    /// Add `bias`, when there is one, to the logits it belongs to.
    pub(super) fn apply(bias: Option<&Self>, mut logits: Vec<f32>) -> Vec<f32> {
        if let Some(Self(bias)) = bias {
            for (logit, b) in logits.iter_mut().zip(bias) {
                *logit += b;
            }
        }
        logits
    }

    pub(super) fn bytes(&self) -> usize {
        std::mem::size_of_val(&self.0[..])
    }
}
