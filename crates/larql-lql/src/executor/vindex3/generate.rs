//! Greedy generation over the session's program: the one path `INFER … GENERATE` and `CAPTURE … GENERATE` both
//! run, so the tokens a capture is taken along are the tokens INFER prints.

use larql_inference::layer_graph::generate::detok::Detokenizer;
use larql_inference::vindex3::{continue_session, SessionGeneration, Vindex3Session};
use larql_inference::{EosConfig, SamplingConfig};
use larql_vindex::format::vindex3::knowledge::KnowledgeOverlay;
use larql_vindex::format::vindex3::opplan::exec::operands::OperandSource;
use larql_vindex::format::vindex3::opplan::exec::prefill_prepared;
use larql_vindex::format::vindex3::opplan::exec::prepared::{ExecutionSlice, PreparedOperands};
use larql_vindex::tokenizers::Tokenizer;

use super::{confirm_patched_weights_ran, execution_overrides, v3_continuation, V3Runtime};
use crate::error::LqlError;

/// Batch-prefill `prompt_ids` into a fresh continuation, then continue greedily for up to `max_new` tokens,
/// stopping before a built-in stop token. Returns the generated ids and their decoded text.
pub(crate) fn greedy_generate(
    runtime: &V3Runtime,
    overlay: &KnowledgeOverlay,
    tokenizer: &Tokenizer,
    prompt_ids: &[u32],
    max_new: usize,
) -> Result<(SessionGeneration, String), LqlError> {
    let mut kv = v3_continuation(runtime)?.build();
    let overrides = execution_overrides(runtime, overlay)?;
    // One set of operands serves the whole statement: the prompt and the tokens after it read the same image,
    // and loading it is the dearest part of a short generation.
    let source = match &overrides {
        Some(ov) => OperandSource::overlaid(runtime.store(), ov),
        None => runtime.operands(),
    };
    let (plan, backend) = (runtime.plan(), runtime.backend());
    let loaded;
    let resident = match &overrides {
        None => runtime
            .resident()
            .map_err(|e| LqlError::exec("v3 operand load failed", e))?,
        Some(_) => None,
    };
    let operands = match resident {
        Some(ops) => ops,
        None => {
            loaded = PreparedOperands::load(plan, source, backend, ExecutionSlice::Full)
                .map_err(|e| LqlError::exec("v3 operand load failed", e))?;
            &loaded
        }
    };
    confirm_patched_weights_ran(overrides.as_ref())?;
    let prefill_logits = prefill_prepared(plan, operands, prompt_ids, backend, &mut *kv)
        .map_err(|e| LqlError::exec("v3 prefill failed", e))?
        .logits
        .ok_or_else(|| LqlError::Execution("v3 prefill produced no logits".into()))?;
    let mut session = Vindex3Session::over_prepared(plan, operands, backend, &mut *kv)
        .map_err(|e| LqlError::exec("v3 session failed", e))?;
    let mut detok = Detokenizer::new(tokenizer);
    detok.seed(prompt_ids);
    let mut text = String::new();
    let result = continue_session(
        &mut session,
        prefill_logits,
        max_new,
        SamplingConfig::greedy(),
        &EosConfig::builtin(),
        |id| text.push_str(&detok.push(id)),
    )
    .map_err(|e| LqlError::exec("v3 decode failed", e))?;
    Ok((result, text))
}
