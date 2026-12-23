//! Greedy generation over the session's program: the one path `INFER … GENERATE` and `CAPTURE … GENERATE` both
//! run, so the tokens a capture is taken along are the tokens INFER prints.

use std::path::Path;

use larql_inference::layer_graph::generate::detok::Detokenizer;
use larql_inference::layer_graph::generate::{resolve_stop_ids, StopIdsError};
use larql_inference::vindex3::{continue_session, SessionGeneration, Vindex3Session};
use larql_inference::{EosConfig, SamplingConfig};
use larql_vindex::format::vindex3::knowledge::KnowledgeOverlay;
use larql_vindex::format::vindex3::opplan::exec::operands::OperandSource;
use larql_vindex::format::vindex3::opplan::exec::prefill_prepared;
use larql_vindex::format::vindex3::opplan::exec::prepared::{ExecutionSlice, PreparedOperands};
use larql_vindex::tokenizers::Tokenizer;
use larql_vindex::VindexError;

use super::{confirm_patched_weights_ran, execution_overrides, v3_continuation, V3Runtime};
use crate::error::LqlError;

/// The tokens a generation stops before, and what a reader must know about them.
pub(crate) struct DeclaredStops {
    /// The stop ids alone. The decode loop compares ids and never a token's text, so a stop left as a string
    /// would stop nothing.
    pub(crate) eos: EosConfig,
    /// Set where the container declares no stop, or one the loop cannot honour.
    pub(crate) note: Option<String>,
}

/// The stops the container at `path` declares, as the ids its tokenizer gives them. A container that declares
/// none generates the full count, and the note says so; a tokenizer that does not load is an error.
pub(crate) fn declared_stops(path: &Path) -> Result<DeclaredStops, LqlError> {
    let stops = match resolve_stop_ids(path) {
        Ok(stops) => stops,
        // Not the error's own text: it names the container's path, and a capture's provenance and a server's
        // answer carry this note to clients that are not told where the container is.
        Err(StopIdsError::NoStops { .. }) => {
            return Ok(DeclaredStops {
                eos: EosConfig::empty(),
                note: Some(
                    "note: generation runs to the full count: the container declares no \
                     end-of-sequence token its tokenizer has"
                        .into(),
                ),
            })
        }
        Err(e @ StopIdsError::Tokenizer { .. }) => {
            return Err(LqlError::exec("failed to resolve the stop tokens", e))
        }
    };
    let note = (!stops.unresolved.is_empty()).then(|| {
        format!(
            "note: declared stop(s) not honoured, because none is a single token of the tokenizer: {}",
            stops.unresolved.join(", ")
        )
    });
    let eos = stops
        .ids
        .into_iter()
        .fold(EosConfig::empty(), EosConfig::with_eos_id);
    Ok(DeclaredStops { eos, note })
}

/// Batch-prefill `prompt_ids` into a fresh continuation, then continue greedily for up to `max_new` tokens,
/// stopping before a token of `eos`. Returns the generated ids and their decoded text.
pub(crate) fn greedy_generate(
    runtime: &V3Runtime,
    overlay: &KnowledgeOverlay,
    tokenizer: &Tokenizer,
    prompt_ids: &[u32],
    max_new: usize,
    eos: &EosConfig,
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
    let operands = PreparedOperands::load(plan, source, backend, ExecutionSlice::Full)
        .map_err(prefill_failed)?;
    confirm_patched_weights_ran(overrides.as_ref())?;
    let prefill_logits = prefill_prepared(plan, &operands, prompt_ids, backend, &mut *kv)
        .map_err(prefill_failed)?
        .logits
        .ok_or_else(|| LqlError::Execution("v3 prefill produced no logits".into()))?;
    let mut session = Vindex3Session::over_prepared(plan, &operands, backend, &mut *kv)
        .map_err(|e| LqlError::exec("v3 session failed", e))?;
    let mut detok = Detokenizer::new(tokenizer);
    detok.seed(prompt_ids);
    let mut text = String::new();
    let result = continue_session(
        &mut session,
        prefill_logits,
        max_new,
        SamplingConfig::greedy(),
        eos,
        |id| text.push_str(&detok.push(id)),
    )
    .map_err(|e| LqlError::exec("v3 decode failed", e))?;
    Ok((result, text))
}

/// Loading the operands is the prompt pass's first step, so a failure in either is the prompt pass failing.
fn prefill_failed(e: VindexError) -> LqlError {
    LqlError::exec("v3 prefill failed", e)
}
