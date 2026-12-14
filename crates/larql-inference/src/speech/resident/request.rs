//! One utterance request, transport-free: what to say and how, with every
//! field but the text optional and falling back to the server's defaults.
//! Where the request came from and where its frames go are the front
//! end's business; this is only the part the model needs.

use std::path::PathBuf;

use ndarray::Array2;

use super::error::RequestError;
use crate::speech::moss_sampling::{DecodeMode, MossSampling};
use crate::speech::token_rows::{read_token_rows_bounded, MAX_VOICE_REFERENCE_BYTES};

/// The most frames one request may ask for: 10 minutes of audio at the
/// model's 12.5 frames per second (`SECONDS_PER_FRAME` = 80 ms). Every
/// frame is a backbone step plus the depth micro-steps, so this bounds
/// how long one request can hold a server that serves in sequence.
pub const MAX_FRAMES_PER_REQUEST: usize = 7_500;

/// A request's choice of voice, when it makes one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VoiceSelection {
    /// Explicitly no reference: the model's unconditioned voice, even
    /// when the server has a default voice.
    Unconditioned,
    /// A token-row voice reference at this path.
    File(PathBuf),
}

/// What a request asks for. `None` inherits the server default.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UtteranceRequest {
    pub text: Option<String>,
    pub voice: Option<VoiceSelection>,
    pub seed: Option<u64>,
    pub max_frames: Option<usize>,
    pub greedy: Option<bool>,
}

/// The server-side defaults a request falls back to, validated once.
#[derive(Debug, Clone)]
pub struct UtteranceDefaults {
    voice: Option<Array2<u32>>,
    seed: u64,
    max_frames: usize,
    greedy: bool,
}

impl UtteranceDefaults {
    /// `voice` is an already-read reference (read it once, at startup,
    /// rather than once per request).
    pub fn new(
        voice: Option<Array2<u32>>,
        seed: u64,
        max_frames: usize,
        greedy: bool,
    ) -> Result<Self, RequestError> {
        validate_max_frames(max_frames)?;
        Ok(Self {
            voice,
            seed,
            max_frames,
            greedy,
        })
    }

    pub fn has_voice(&self) -> bool {
        self.voice.is_some()
    }
}

/// A request with its defaults applied and its voice reference read.
#[derive(Debug, Clone)]
pub struct ResolvedUtterance {
    pub text: String,
    pub voice: Option<Array2<u32>>,
    pub seed: u64,
    pub max_frames: usize,
    pub mode: DecodeMode,
}

impl ResolvedUtterance {
    /// The decode mode for a greedy flag: greedy, or the reference's
    /// default sampling.
    pub fn mode_for(greedy: bool) -> DecodeMode {
        if greedy {
            DecodeMode::Greedy
        } else {
            DecodeMode::Sampled(MossSampling::default())
        }
    }
}

impl UtteranceRequest {
    /// Apply `defaults`, validate, and read the request's voice reference
    /// (`rvq` ids per row). A request-named voice file must be a regular
    /// file within [`MAX_VOICE_REFERENCE_BYTES`].
    pub fn resolve(
        self,
        defaults: &UtteranceDefaults,
        rvq: usize,
    ) -> Result<ResolvedUtterance, RequestError> {
        let text = match self.text {
            Some(text) if !text.trim().is_empty() => text,
            _ => return Err(RequestError::MissingText),
        };
        let max_frames = self.max_frames.unwrap_or(defaults.max_frames);
        validate_max_frames(max_frames)?;
        let voice = match self.voice {
            None => defaults.voice.clone(),
            Some(VoiceSelection::Unconditioned) => None,
            Some(VoiceSelection::File(path)) => Some(read_token_rows_bounded(
                &path,
                rvq,
                MAX_VOICE_REFERENCE_BYTES,
            )?),
        };
        Ok(ResolvedUtterance {
            text,
            voice,
            seed: self.seed.unwrap_or(defaults.seed),
            max_frames,
            mode: ResolvedUtterance::mode_for(self.greedy.unwrap_or(defaults.greedy)),
        })
    }
}

/// Refuse a frame cap outside `1..=MAX_FRAMES_PER_REQUEST`.
pub fn validate_max_frames(requested: usize) -> Result<(), RequestError> {
    if requested == 0 || requested > MAX_FRAMES_PER_REQUEST {
        return Err(RequestError::MaxFramesOutOfRange {
            requested,
            max: MAX_FRAMES_PER_REQUEST,
        });
    }
    Ok(())
}
