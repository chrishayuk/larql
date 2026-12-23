//! The one prefill → sample → decode loop behind every generator here, and what
//! it reports when a step fails.

use larql_inference::kv_engine::EngineError;
use ndarray::Array2;

/// What a checked generation produced.
///
/// `tokens` is every token emitted before the stream ended; `error` is why it
/// ended early, when an engine step failed. A stream with `error: Some` is not
/// a complete answer — the tokens are what came out before the failure, and a
/// caller must not present them as the model's continuation.
#[derive(Debug)]
pub struct EngineGeneration {
    pub tokens: Vec<u32>,
    pub error: Option<EngineError>,
}

impl EngineGeneration {
    pub(super) fn empty() -> Self {
        Self {
            tokens: Vec::new(),
            error: None,
        }
    }

    /// The tokens, for generators whose signature has no room for a failure.
    /// It is written to stderr there: a truncated stream with nothing said
    /// reads as a finished answer.
    pub(super) fn into_tokens_reporting_failure(self) -> Vec<u32> {
        if let Some(error) = &self.error {
            eprintln!(
                "[larql] generation stopped early after {} token(s): {error}",
                self.tokens.len()
            );
        }
        self.tokens
    }
}

/// A sampled token and its text; `None` when nothing is left to emit.
pub(super) type Sampled = Result<Option<(u32, String)>, EngineError>;

/// The failure for logits that select nothing, such as an all-NaN row.
pub(super) fn no_candidate() -> EngineError {
    EngineError::BackendFailure {
        details: "the model produced no finite logit to choose a token from".into(),
    }
}

/// Run `step` for up to `max_new_tokens` tokens.
///
/// `step(None)` is the prefill and `step(Some(id))` a decode; `sample` sees the
/// tokens emitted so far.
pub(super) fn drive(
    max_new_tokens: usize,
    mut step: impl FnMut(Option<u32>) -> Result<Array2<f32>, EngineError>,
    mut sample: impl FnMut(&[u32], &Array2<f32>) -> Sampled,
    is_stop: impl Fn(u32, &str) -> bool,
    on_token: &mut dyn FnMut(u32, &str),
) -> EngineGeneration {
    let mut out = EngineGeneration::empty();
    let mut previous = None;
    while out.tokens.len() < max_new_tokens {
        let sampled = step(previous).and_then(|hidden| sample(&out.tokens, &hidden));
        let (id, text) = match sampled {
            Ok(Some(token)) => token,
            Ok(None) => break,
            Err(error) => {
                out.error = Some(error);
                break;
            }
        };
        on_token(id, &text);
        out.tokens.push(id);
        if is_stop(id, &text) {
            break;
        }
        previous = Some(id);
    }
    out
}
