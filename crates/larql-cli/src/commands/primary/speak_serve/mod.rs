//! `larql speak-serve` — the speech model, resident.
//!
//! `run --speak` pays the whole load bill for one utterance: safetensors
//! load, the Q4_K quantisation pass, tokenizer — tens of seconds before a
//! single frame exists, against generation that finishes in a few. This
//! subcommand pays it once and then serves utterances against the hot
//! model. The model side — loading, quantising, serving one utterance —
//! is `larql_inference::speech::resident`; this module is only the
//! transport: arguments ([`args`]), the request protocol ([`protocol`]),
//! the FIFOs and request-named paths ([`fifo`], which also states the
//! threat model), and what gets reported ([`report`]). [`server`] wires
//! them together.
//!
//! It is the process-level step towards `docs/tts-funnel.md` §5's "keep
//! the speech machine hot" — not the realtime runtime itself (no ring
//! buffer, no audio callback), and the codec stays external (§6).

mod args;
mod fifo;
mod protocol;
mod report;
mod server;

#[cfg(test)]
mod tests;

pub use args::SpeakServeArgs;
pub use server::run;
