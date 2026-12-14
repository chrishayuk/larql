//! Loading a resident speech model from a checkpoint directory — the one
//! loader `larql run --speak` and `larql speak-serve` share.
//!
//! Until TTS funnel step 6 moves the model into the vindex, the model is
//! the checkpoint's safetensors directory. The happy path needs a real
//! checkpoint, so it is exercised by the ignored model-backed tests; the
//! refusals before any weight is read are unit-tested.

use std::path::Path;
use std::time::Instant;

use larql_models::architectures::moss_tts_realtime::MOSS_TTS_REALTIME_MODEL_TYPE;
use larql_models::loading::safetensors::load_model_dir;
use larql_models::speech::moss_tts_realtime::{
    depth_transformer_model, load_moss_tts_aux_from_safetensors, MossTtsRealtimeConfig,
};

use super::error::ResidentSpeechError;
use super::model::{ResidentSpeech, SpeechBackend};
use crate::tokenizer::load_tokenizer;

/// The checkpoint file whose presence marks a model directory.
const CONFIG_JSON: &str = "config.json";

/// A loaded model and what loading it cost.
pub struct LoadedSpeech {
    pub speech: ResidentSpeech,
    /// Wall seconds for weights, auxiliary tables and tokenizer.
    pub load_seconds: f64,
}

impl ResidentSpeech {
    /// The cheap check [`Self::load_dir`] starts with: is there a
    /// `config.json` under `model_dir`? A front end can run it before its
    /// own argument checks to keep its error order, then load.
    pub fn check_dir(model_dir: &Path) -> Result<(), ResidentSpeechError> {
        if model_dir.join(CONFIG_JSON).is_file() {
            Ok(())
        } else {
            Err(ResidentSpeechError::NotACheckpoint {
                dir: model_dir.to_path_buf(),
            })
        }
    }

    /// Load the MOSS-TTS-Realtime checkpoint at `model_dir`: backbone
    /// weights, configuration, auxiliary audio tables and depth
    /// transformer, tokenizer. Refuses any other family — the speech
    /// pipeline runs exactly the architecture that declares it.
    pub fn load_dir(
        model_dir: &Path,
        backend: SpeechBackend,
    ) -> Result<LoadedSpeech, ResidentSpeechError> {
        Self::check_dir(model_dir)?;
        let config_path = model_dir.join(CONFIG_JSON);
        let started = Instant::now();
        let weights = load_model_dir(model_dir)?;
        let family = weights.arch.family();
        if family != MOSS_TTS_REALTIME_MODEL_TYPE {
            return Err(ResidentSpeechError::WrongFamily {
                expected: MOSS_TTS_REALTIME_MODEL_TYPE,
                found: family.to_string(),
            });
        }
        let config_json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&config_path)?)?;
        let config = MossTtsRealtimeConfig::from_config_json(&config_json)?;
        let aux =
            load_moss_tts_aux_from_safetensors(model_dir, weights.arch.as_ref(), config.clone())?;
        let depth = depth_transformer_model(aux.local, &config)?;
        let tokenizer = load_tokenizer(model_dir)?;
        let load_seconds = started.elapsed().as_secs_f64();
        Ok(LoadedSpeech {
            speech: ResidentSpeech::from_parts(
                backend,
                weights,
                aux.audio_embed_tables,
                depth,
                config,
                tokenizer,
            ),
            load_seconds,
        })
    }
}
