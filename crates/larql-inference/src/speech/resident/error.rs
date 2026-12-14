//! Errors from loading a resident speech model and serving utterances
//! against it. Variants carry facts, not front-end wording: the CLI says
//! `--speak expects …` or `speak-serve expects …` itself.

use std::path::PathBuf;

use larql_models::ModelError;

use crate::error::InferenceError;
use crate::kv_engine::EngineError;
use crate::speech::token_rows::TokenRowsError;

#[derive(Debug, thiserror::Error)]
pub enum ResidentSpeechError {
    /// The model path has no `config.json`: it is not a checkpoint
    /// directory (vindex residency is TTS funnel step 6).
    #[error("no config.json under {dir:?}")]
    NotACheckpoint { dir: PathBuf },
    /// The checkpoint is a family the speech pipeline does not run.
    #[error("expected a {expected} model; this is {found:?}")]
    WrongFamily {
        expected: &'static str,
        found: String,
    },
    #[error(transparent)]
    Model(#[from] ModelError),
    #[error(transparent)]
    Inference(#[from] InferenceError),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    /// Q4_K quantisation refused the weights (message from the packer).
    #[error("{0}")]
    Quantise(String),
    #[error(transparent)]
    Generation(#[from] EngineError),
    #[error("generation produced no frames before EOS")]
    NoFrames,
    #[error(transparent)]
    Request(#[from] RequestError),
}

/// A request that cannot be served as written.
#[derive(Debug, thiserror::Error)]
pub enum RequestError {
    #[error("request has no text:")]
    MissingText,
    #[error("max-frames {requested} is outside 1..={max}")]
    MaxFramesOutOfRange { requested: usize, max: usize },
    #[error("voice: {0}")]
    Voice(#[from] TokenRowsError),
}
