//! `invoke` in the reference runtime: the host runs the acquired program;
//! the machine passes the limits, spends the steps, shapes the outcome and
//! keeps the record.

use std::sync::Arc;

use super::Machine;
use crate::capability::{
    CallBudget, CallLimits, CallOutcome, Capabilities, InvocationRecord, Receipt,
};
use crate::error::{outcome, refused, step, Cause, ProgramError, Result};
use crate::ir::OnRefusal;
use crate::tensor::{Tensor, Value};

impl<'a> Machine<'a> {
    /// Bind the host that runs the program's acquired programs, and the
    /// caller's budget for them. Every `(program, contract)` the program
    /// invokes must be held by the host, with the signature the program
    /// uses. A program that invokes nothing needs no host.
    pub fn with_capabilities(
        mut self,
        host: &'a dyn Capabilities,
        budget: CallBudget,
    ) -> Result<Self> {
        for ((program, contract), &(inputs, results)) in &self.admitted.report().invocations {
            let held = host.signature(program, contract)?;
            if (held.inputs, held.results) != (inputs, results) {
                return refused(format!(
                    "program {program} under contract {contract} takes {} and gives {}, \
                     but is invoked with {inputs} and {results}",
                    held.inputs, held.results
                ));
            }
        }
        self.host = Some(host);
        self.call_budget = Some(budget);
        self.session_calls_left = budget.steps_per_session;
        Ok(self)
    }

    /// The invocations of the last step fed, in order. If that step was
    /// refused, its state changes did not take effect, but the calls ran.
    pub fn invocations(&self) -> &[InvocationRecord] {
        &self.invocations
    }

    pub(super) fn invoke(
        &mut self,
        program: &str,
        contract: &str,
        results: usize,
        refusal: OnRefusal,
        args: &[Value],
        path: &str,
    ) -> Result<Vec<Value>> {
        let (Some(host), Some(_)) = (self.host, self.call_budget) else {
            return refused("this program invokes acquired programs and no host is bound");
        };
        self.spend(args.len() + results + 1)?;
        let args = args
            .iter()
            .map(|a| a.integer())
            .collect::<Result<Vec<i64>>>()?;
        let limits = CallLimits {
            steps: self.step_calls_left.min(self.session_calls_left),
        };
        let receipt = host.invoke(program, contract, &args, limits);
        if receipt.program != program || receipt.contract != contract {
            return step("the host's receipt is for another program or contract");
        }
        if receipt.logical_steps > limits.steps
            && matches!(receipt.outcome, CallOutcome::Success(_))
        {
            return step("the host reports a success beyond the limits it was given");
        }
        let spent = receipt.logical_steps.min(limits.steps);
        self.step_calls_left -= spent;
        self.session_calls_left -= spent;
        let code = receipt.outcome.code();
        let aborted = code != 0 && refusal == OnRefusal::Abort;
        let values = match &receipt.outcome {
            CallOutcome::Success(v) if v.len() != results => Err(ProgramError::Step(format!(
                "the host gave {} results, not {results}",
                v.len()
            ))),
            CallOutcome::Success(v) => Ok(v.clone()),
            _ => Ok(Vec::new()),
        };
        self.invocations.push(InvocationRecord {
            step: self.step,
            path: path.to_string(),
            args,
            limits,
            code,
            aborted,
            receipt: receipt.clone(),
        });
        let values = values?;
        if aborted {
            return abort(&receipt);
        }
        let mut out: Vec<Value> = (0..results)
            .map(|i| {
                let one: Vec<i64> = values.get(i).copied().into_iter().collect();
                Ok(Arc::new(Tensor::i64s(&[one.len()], one)?))
            })
            .collect::<Result<_>>()?;
        out.push(Arc::new(Tensor::i64s(&[], vec![code])?));
        Ok(out)
    }
}

/// A refused invocation under `"refusal": "abort"`: the step is refused with
/// the outcome's own cause.
fn abort<T>(receipt: &Receipt) -> Result<T> {
    let detail = format!(
        "invocation of {} under {}",
        &receipt.program[..12],
        &receipt.contract[..12]
    );
    match &receipt.outcome {
        CallOutcome::OutsideDomain { argument } => outcome(
            Cause::OutsideDomain,
            format!("{detail}: argument {argument}"),
        ),
        CallOutcome::Exhausted { limit } => {
            Err(ProgramError::Limit(format!("{detail}: {limit} exhausted")))
        }
        CallOutcome::Undefined => outcome(Cause::Undefined, detail),
        CallOutcome::Failed { error } => outcome(Cause::Failed, format!("{detail}: {error}")),
        CallOutcome::Unrepresentable => outcome(Cause::Unrepresentable, detail),
        CallOutcome::Success(_) => step("a success is not a refusal"),
    }
}
