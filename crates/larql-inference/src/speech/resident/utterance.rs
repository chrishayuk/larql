//! Serving one utterance against a [`ResidentSpeech`]: build its prompt,
//! then generate its frames, timing each one. Everything per-utterance —
//! prompt, KV cache, RNG — is created here and dropped at the end, so the
//! resident model is never mutated by serving.
//!
//! The two steps are separate so a caller can report the prompt before
//! paying for anything else (`run --speak` prints it before quantising).

use std::time::Instant;

use ndarray::Array2;

use super::error::ResidentSpeechError;
use super::model::ResidentSpeech;
use super::request::ResolvedUtterance;
use crate::speech::moss_prompt::{build_prompt, MossPrompt};
use crate::speech::moss_realtime::{generate_frames_streaming, MossGeneration};
use crate::speech::moss_sampling::DecodeMode;
use crate::speech::stream_timing::SECONDS_PER_FRAME;

/// An utterance whose prompt is built, ready to generate.
#[derive(Debug)]
pub struct PreparedUtterance {
    pub prompt: MossPrompt,
    /// Frames in the voice reference spliced into the prompt, if any.
    pub voice_frames: Option<usize>,
    pub seed: u64,
    pub max_frames: usize,
    pub mode: DecodeMode,
}

/// A finished generation with its timings.
#[derive(Debug)]
pub struct SpokenUtterance {
    pub generation: MossGeneration,
    /// Wall seconds from generation start to the last frame.
    pub generate_seconds: f64,
    /// Seconds after generation start at which each frame existed.
    pub frame_instants: Vec<f64>,
}

impl SpokenUtterance {
    /// Frames up to (excluding) EOS — what a codec should decode.
    pub fn emitted(&self) -> &[Vec<u32>] {
        self.generation.emitted()
    }

    /// Seconds of audio the emitted frames decode to.
    pub fn audio_seconds(&self) -> f64 {
        self.emitted().len() as f64 * SECONDS_PER_FRAME
    }

    /// Time to first frame, measured from generation start.
    pub fn first_frame_seconds(&self) -> Option<f64> {
        self.frame_instants.first().copied()
    }
}

impl ResidentSpeech {
    /// Build the prompt for `utterance` (voice-clone splice when it has a
    /// reference).
    pub fn prepare(
        &self,
        utterance: &ResolvedUtterance,
    ) -> Result<PreparedUtterance, ResidentSpeechError> {
        let reference: Option<&Array2<u32>> = utterance.voice.as_ref();
        let prompt = build_prompt(&self.tokenizer, &self.config, reference, &utterance.text)?;
        Ok(PreparedUtterance {
            prompt,
            voice_frames: reference.map(Array2::nrows),
            seed: utterance.seed,
            max_frames: utterance.max_frames,
            mode: utterance.mode,
        })
    }

    /// Generate `prepared`'s frames. `on_frame(index, codes)` fires the
    /// moment each frame exists, after its arrival time is recorded, so a
    /// live consumer can forward it before any further compute. A
    /// generation that reaches EOS before emitting anything is an error.
    pub fn generate(
        &self,
        prepared: &PreparedUtterance,
        mut on_frame: impl FnMut(usize, &[u32]),
    ) -> Result<SpokenUtterance, ResidentSpeechError> {
        let mut frame_instants: Vec<f64> = Vec::new();
        let started = Instant::now();
        let generation = self.with_view(|view| {
            generate_frames_streaming(
                self.backend.as_ref(),
                &self.weights,
                view.backbone_ffn,
                &self.audio_tables,
                &self.depth,
                view.depth_ffn,
                &self.config,
                &prepared.prompt.prefill_matrix,
                &prepared.prompt.text_queue,
                prepared.prompt.text_pad_id,
                prepared.max_frames,
                prepared.mode,
                prepared.seed,
                view.backbone_attn,
                view.depth_attn,
                |index, codes| {
                    frame_instants.push(started.elapsed().as_secs_f64());
                    on_frame(index, codes);
                },
            )
        })?;
        let generate_seconds = started.elapsed().as_secs_f64();
        if generation.emitted().is_empty() {
            return Err(ResidentSpeechError::NoFrames);
        }
        Ok(SpokenUtterance {
            generation,
            generate_seconds,
            frame_instants,
        })
    }
}
