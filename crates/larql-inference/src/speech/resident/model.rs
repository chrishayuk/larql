//! The resident speech model: everything an utterance executes against,
//! loaded (and optionally quantised) once and then borrowed by every
//! utterance. Per-utterance state — the prompt, the KV cache, the RNG —
//! never lives here; it is built fresh by [`super::utterance`] each time,
//! which is what makes serving one utterance after another safe.

use std::time::Instant;

use larql_compute::ffn::q4k_weight::Q4kFfn;
use larql_compute::{KvIndex, PackedAttnIndex};
use larql_models::speech::moss_tts_realtime::{DepthTransformerModel, MossTtsRealtimeConfig};
use larql_models::ModelWeights;
use ndarray::Array2;

use super::error::ResidentSpeechError;
use crate::ffn::{FfnBackend, WeightFfn};
use crate::EngineBackend;

/// Which backend the backbone runs on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeechBackend {
    /// CPU only.
    Cpu,
    /// The default composition: Metal + CPU fallback when built with the
    /// `gpu` feature, CPU otherwise. The depth transformer stays on CPU.
    Default,
}

impl SpeechBackend {
    fn build(self) -> Box<dyn EngineBackend> {
        match self {
            Self::Cpu => crate::cpu_engine_backend(),
            Self::Default => crate::default_engine_backend(),
        }
    }
}

/// Q4_K-packed FFNs and attention projections for both transformers.
struct Quantised {
    backbone_ffn: Q4kFfn,
    depth_ffn: Q4kFfn,
    backbone_attn: PackedAttnIndex,
    depth_attn: PackedAttnIndex,
}

/// The FFN and attention views one generation runs with.
pub(super) struct ExecutionView<'a> {
    pub backbone_ffn: &'a dyn FfnBackend,
    pub depth_ffn: &'a dyn FfnBackend,
    pub backbone_attn: Option<&'a dyn KvIndex>,
    pub depth_attn: Option<&'a dyn KvIndex>,
}

/// A loaded speech model, resident for as long as the value lives.
pub struct ResidentSpeech {
    pub(super) backend: Box<dyn EngineBackend>,
    pub(super) weights: ModelWeights,
    pub(super) audio_tables: Vec<Array2<f32>>,
    pub(super) depth: DepthTransformerModel,
    pub(super) config: MossTtsRealtimeConfig,
    pub(super) tokenizer: tokenizers::Tokenizer,
    quantised: Option<Quantised>,
}

impl ResidentSpeech {
    /// Assemble a resident model from already-loaded parts. The checkpoint
    /// loader ([`Self::load_dir`]) ends here; tests build one from the
    /// synthetic model.
    pub fn from_parts(
        backend: SpeechBackend,
        weights: ModelWeights,
        audio_tables: Vec<Array2<f32>>,
        depth: DepthTransformerModel,
        config: MossTtsRealtimeConfig,
        tokenizer: tokenizers::Tokenizer,
    ) -> Self {
        Self {
            backend: backend.build(),
            weights,
            audio_tables,
            depth,
            config,
            tokenizer,
            quantised: None,
        }
    }

    /// Quantise both transformers' FFNs and attention projections to
    /// Q4_K. Paid once for the life of the value; every later utterance
    /// runs on the packed weights. Returns the seconds it took. On error
    /// the model stays dense.
    pub fn quantize_q4(&mut self) -> Result<f64, ResidentSpeechError> {
        let started = Instant::now();
        let quantised = Quantised {
            backbone_ffn: Q4kFfn::quantize_from(&self.weights)
                .map_err(ResidentSpeechError::Quantise)?,
            depth_ffn: Q4kFfn::quantize_from(&self.depth.weights)
                .map_err(ResidentSpeechError::Quantise)?,
            backbone_attn: PackedAttnIndex::quantize_from(&self.weights)
                .map_err(ResidentSpeechError::Quantise)?,
            depth_attn: PackedAttnIndex::quantize_from(&self.depth.weights)
                .map_err(ResidentSpeechError::Quantise)?,
        };
        self.quantised = Some(quantised);
        Ok(started.elapsed().as_secs_f64())
    }

    /// Whether [`Self::quantize_q4`] has run.
    pub fn is_quantised(&self) -> bool {
        self.quantised.is_some()
    }

    /// The speech model's configuration.
    pub fn config(&self) -> &MossTtsRealtimeConfig {
        &self.config
    }

    /// Run `f` with the FFN/attention view the model currently executes
    /// with: the packed weights when quantised, the dense weights
    /// otherwise. Dense views borrow the weights, so they are built on
    /// this stack frame rather than stored.
    pub(super) fn with_view<R>(&self, f: impl FnOnce(ExecutionView<'_>) -> R) -> R {
        match &self.quantised {
            Some(packed) => f(ExecutionView {
                backbone_ffn: &packed.backbone_ffn,
                depth_ffn: &packed.depth_ffn,
                backbone_attn: Some(&packed.backbone_attn),
                depth_attn: Some(&packed.depth_attn),
            }),
            None => {
                let backbone = WeightFfn {
                    weights: &self.weights,
                };
                let depth = WeightFfn {
                    weights: &self.depth.weights,
                };
                f(ExecutionView {
                    backbone_ffn: &backbone,
                    depth_ffn: &depth,
                    backbone_attn: None,
                    depth_attn: None,
                })
            }
        }
    }
}
