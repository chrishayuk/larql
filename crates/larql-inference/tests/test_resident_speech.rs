//! Model-backed parity for the resident speech model (`speak-serve`).
//!
//! The resident path must produce exactly the tokens the one-shot
//! `run --speak` composition produces for the same text, seed and voice,
//! and serving must not leak state between utterances. CI runs the same
//! properties on the synthetic model (`speech::resident` unit tests); this
//! is the real-checkpoint half.
//!
//! ```text
//! MOSS_TTS_REALTIME_DIR=<checkpoint snapshot dir> \
//!   cargo test -p larql-inference --test test_resident_speech -- --ignored
//! ```

use std::path::{Path, PathBuf};

use larql_inference::ffn::WeightFfn;
use larql_inference::speech::moss_prompt::build_prompt;
use larql_inference::speech::moss_realtime::generate_frames_streaming;
use larql_inference::speech::moss_sampling::{DecodeMode, MossSampling};
use larql_inference::speech::resident::{
    ResidentSpeech, ResolvedUtterance, SpeechBackend, UtteranceDefaults, UtteranceRequest,
};
use larql_inference::tokenizer::load_tokenizer;
use larql_models::loading::safetensors::load_model_dir;
use larql_models::speech::moss_tts_realtime::{
    depth_transformer_model, load_moss_tts_aux_from_safetensors, MossTtsRealtimeConfig,
};

const MODEL_DIR_ENV: &str = "MOSS_TTS_REALTIME_DIR";
const TEXT: &str = "Good evening. The resident model is ready.";
const SEED: u64 = 5;
const MAX_FRAMES: usize = 120;

fn model_dir() -> PathBuf {
    PathBuf::from(
        std::env::var(MODEL_DIR_ENV)
            .unwrap_or_else(|_| panic!("set {MODEL_DIR_ENV} to the checkpoint snapshot directory")),
    )
}

/// The one-shot composition `run --speak` used before the resident
/// loader existed, spelled out directly against the substrate.
fn one_shot_frames(dir: &Path) -> Vec<Vec<u32>> {
    let weights = load_model_dir(dir).expect("weights");
    let config_json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).expect("config"))
            .expect("json");
    let config = MossTtsRealtimeConfig::from_config_json(&config_json).expect("config");
    let aux = load_moss_tts_aux_from_safetensors(dir, weights.arch.as_ref(), config.clone())
        .expect("aux");
    let depth = depth_transformer_model(aux.local, &config).expect("depth");
    let tokenizer = load_tokenizer(dir).expect("tokenizer");
    let prompt = build_prompt(&tokenizer, &config, None, TEXT).expect("prompt");
    let backend = larql_inference::cpu_engine_backend();
    let generation = generate_frames_streaming(
        backend.as_ref(),
        &weights,
        &WeightFfn { weights: &weights },
        &aux.audio_embed_tables,
        &depth,
        &WeightFfn {
            weights: &depth.weights,
        },
        &config,
        &prompt.prefill_matrix,
        &prompt.text_queue,
        prompt.text_pad_id,
        MAX_FRAMES,
        DecodeMode::Sampled(MossSampling::default()),
        SEED,
        None,
        None,
        |_, _| {},
    )
    .expect("generate");
    generation.emitted().to_vec()
}

fn resident_frames(speech: &ResidentSpeech, utterance: &ResolvedUtterance) -> Vec<Vec<u32>> {
    let prepared = speech.prepare(utterance).expect("prepare");
    speech
        .generate(&prepared, |_, _| {})
        .expect("generate")
        .emitted()
        .to_vec()
}

#[test]
#[ignore = "needs a MOSS-TTS-Realtime checkpoint: set MOSS_TTS_REALTIME_DIR"]
fn resident_speech_matches_the_one_shot_path() {
    let dir = model_dir();
    let loaded = ResidentSpeech::load_dir(&dir, SpeechBackend::Cpu).expect("load");
    let speech = loaded.speech;
    let defaults = UtteranceDefaults::new(None, SEED, MAX_FRAMES, false).expect("defaults");
    let utterance = UtteranceRequest {
        text: Some(TEXT.to_string()),
        ..UtteranceRequest::default()
    }
    .resolve(&defaults, speech.config().rvq)
    .expect("resolve");

    let first = resident_frames(&speech, &utterance);
    assert!(!first.is_empty());
    // A second utterance on the same resident model: no state carried over.
    assert_eq!(resident_frames(&speech, &utterance), first);
    assert_eq!(one_shot_frames(&dir), first);
}
