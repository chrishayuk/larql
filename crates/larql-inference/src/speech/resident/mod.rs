//! The speech model kept resident: load (and quantise) once, then serve
//! utterance after utterance against it.
//!
//! The split is the one `larql speak-serve` (contributed by Sam Sheppard,
//! PR #257) was built around: **resident model state** — weights, audio
//! tables, depth transformer, tokenizer, backend, optional Q4_K packing —
//! lives in [`ResidentSpeech`] and is only ever borrowed; **per-utterance
//! computation** — the request's defaults and voice, its prompt, its KV
//! cache and RNG — is built fresh for each utterance in [`utterance`].
//! `larql run --speak` is the one-utterance case of the same machinery.
//!
//! Transport is not here: how requests arrive, where frames and replies
//! are written, and which paths a request may name are the front end's
//! concerns.

pub mod error;
pub mod load_dir;
pub mod model;
pub mod request;
pub mod utterance;

#[cfg(test)]
mod tests;

pub use error::{RequestError, ResidentSpeechError};
pub use load_dir::LoadedSpeech;
pub use model::{ResidentSpeech, SpeechBackend};
pub use request::{
    validate_max_frames, ResolvedUtterance, UtteranceDefaults, UtteranceRequest, VoiceSelection,
    MAX_FRAMES_PER_REQUEST,
};
pub use utterance::{PreparedUtterance, SpokenUtterance};
