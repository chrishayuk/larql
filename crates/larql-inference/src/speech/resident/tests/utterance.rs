use crate::speech::resident::{
    ResidentSpeech, ResidentSpeechError, ResolvedUtterance, SpeechBackend, UtteranceDefaults,
    UtteranceRequest,
};
use crate::speech::test_support::{synth_moss_tokenizer, synth_speech_model};

/// Frame cap: bounds every generation and keeps the tests fast.
const MAX_FRAMES: usize = 6;
const SEED: u64 = 7;

fn resident() -> ResidentSpeech {
    let model = synth_speech_model();
    ResidentSpeech::from_parts(
        SpeechBackend::Cpu,
        model.backbone,
        model.audio_tables,
        model.depth,
        model.config,
        synth_moss_tokenizer(),
    )
}

fn utterance(text: &str, greedy: bool) -> ResolvedUtterance {
    UtteranceRequest {
        text: Some(text.to_string()),
        greedy: Some(greedy),
        ..UtteranceRequest::default()
    }
    .resolve(
        &UtteranceDefaults::new(None, SEED, MAX_FRAMES, false).expect("defaults"),
        3,
    )
    .expect("resolve")
}

#[test]
fn generate_times_every_frame_and_forwards_it() {
    let speech = resident();
    assert!(!speech.is_quantised());
    let prepared = speech
        .prepare(&utterance("hello world one two", false))
        .expect("prepare");
    assert!(prepared.voice_frames.is_none());
    let mut seen = Vec::new();
    let spoken = speech
        .generate(&prepared, |index, codes| seen.push((index, codes.to_vec())))
        .expect("generate");
    assert_eq!(seen.len(), spoken.generation.frames.len());
    assert_eq!(spoken.frame_instants.len(), seen.len());
    assert!(spoken.first_frame_seconds().is_some());
    assert!(spoken
        .frame_instants
        .windows(2)
        .all(|pair| pair[0] <= pair[1]));
    assert!(spoken.generate_seconds >= spoken.frame_instants[0]);
    let expected_audio =
        spoken.emitted().len() as f64 * crate::speech::stream_timing::SECONDS_PER_FRAME;
    assert_eq!(spoken.audio_seconds(), expected_audio);
}

/// The resident model is never mutated by serving: the same utterance
/// twice gives the same frames.
#[test]
fn serving_twice_is_deterministic() {
    let speech = resident();
    let run = || {
        let prepared = speech
            .prepare(&utterance("hello world", true))
            .expect("prepare");
        speech
            .generate(&prepared, |_, _| {})
            .expect("generate")
            .generation
            .frames
    };
    assert_eq!(run(), run());
}

#[test]
fn a_voice_reference_is_spliced_into_the_prompt() {
    let speech = resident();
    let mut with_voice = utterance("hello", true);
    with_voice.voice = Some(ndarray::Array2::from_elem((2, speech.config().rvq), 1));
    let prepared = speech.prepare(&with_voice).expect("prepare");
    assert_eq!(prepared.voice_frames, Some(2));
    let plain = speech.prepare(&utterance("hello", true)).expect("prepare");
    assert!(prepared.prompt.prefill_matrix.nrows() > plain.prompt.prefill_matrix.nrows());
}

/// Codebook-0 logit scale that makes the rigged head decisive.
const RIGGED_LOGIT_SCALE: f32 = 100.0;

/// A model whose codebook-0 head is rigged on one hidden coordinate: the
/// audio-EOS row reads `+sign * x0`, every other row `-sign * x0`. For one
/// of the two signs EOS wins frame 0 greedily, whatever `x0`'s sign is.
fn rigged_resident(sign: f32) -> ResidentSpeech {
    let mut model = synth_speech_model();
    let eos = model.config.audio_eos_token();
    let head = &mut model.depth.lm_heads[0];
    head.fill(0.0);
    for row in 0..head.nrows() {
        let direction = if row == eos { sign } else { -sign };
        head[[row, 0]] = direction * RIGGED_LOGIT_SCALE;
    }
    ResidentSpeech::from_parts(
        SpeechBackend::Cpu,
        model.backbone,
        model.audio_tables,
        model.depth,
        model.config,
        synth_moss_tokenizer(),
    )
}

/// A generation that reaches EOS before emitting anything is reported,
/// not handed back as an empty success.
#[test]
fn an_empty_generation_is_an_error() {
    let outcomes: Vec<bool> = [1.0, -1.0]
        .into_iter()
        .map(|sign| {
            let speech = rigged_resident(sign);
            let prepared = speech.prepare(&utterance("hello", true)).expect("prepare");
            matches!(
                speech.generate(&prepared, |_, _| {}),
                Err(ResidentSpeechError::NoFrames)
            )
        })
        .collect();
    assert!(outcomes.contains(&true), "{outcomes:?}");
}

/// The synthetic model's dimensions do not divide into Q4_K blocks, so
/// quantisation refuses, and the model stays dense and usable.
#[test]
fn quantisation_refusal_leaves_the_model_dense() {
    let mut speech = resident();
    let error = speech.quantize_q4().expect_err("toy dims");
    assert!(matches!(error, ResidentSpeechError::Quantise(_)), "{error}");
    assert!(!speech.is_quantised());
    let prepared = speech.prepare(&utterance("hello", true)).expect("prepare");
    speech.generate(&prepared, |_, _| {}).expect("still dense");
}

/// On Q4_K-divisible weights quantisation succeeds once, and every later
/// utterance runs on the packed weights.
#[test]
fn quantised_model_serves_utterances() {
    let model = crate::speech::test_support::synth_q4k_speech_model();
    let mut speech = ResidentSpeech::from_parts(
        SpeechBackend::Cpu,
        model.backbone,
        model.audio_tables,
        model.depth,
        model.config,
        synth_moss_tokenizer(),
    );
    let seconds = speech.quantize_q4().expect("divisible dims");
    assert!(seconds >= 0.0);
    assert!(speech.is_quantised());
    let prepared = speech.prepare(&utterance("hello", true)).expect("prepare");
    let spoken = speech.generate(&prepared, |_, _| {});
    // Packed weights may legitimately reach EOS on the first frame of a
    // random model; anything else is a failure.
    match spoken {
        Ok(spoken) => assert!(!spoken.emitted().is_empty()),
        Err(error) => assert!(matches!(error, ResidentSpeechError::NoFrames), "{error}"),
    }
}

/// The default backend composition constructs (Metal when built with the
/// `gpu` feature on macOS, CPU otherwise).
#[test]
fn default_backend_constructs() {
    let model = synth_speech_model();
    let speech = ResidentSpeech::from_parts(
        SpeechBackend::Default,
        model.backbone,
        model.audio_tables,
        model.depth,
        model.config,
        synth_moss_tokenizer(),
    );
    assert_eq!(speech.config().rvq, crate::speech::test_support::SYNTH_RVQ);
}
