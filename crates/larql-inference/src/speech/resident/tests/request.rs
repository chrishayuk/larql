use std::path::PathBuf;

use ndarray::Array2;

use crate::speech::moss_sampling::DecodeMode;
use crate::speech::resident::{
    RequestError, UtteranceDefaults, UtteranceRequest, VoiceSelection, MAX_FRAMES_PER_REQUEST,
};
use crate::speech::stream_timing::SECONDS_PER_FRAME;

const RVQ: usize = 3;
const DEFAULT_SEED: u64 = 11;
const DEFAULT_MAX_FRAMES: usize = 40;

fn default_voice() -> Array2<u32> {
    Array2::from_elem((2, RVQ), 5)
}

fn defaults(voice: Option<Array2<u32>>) -> UtteranceDefaults {
    UtteranceDefaults::new(voice, DEFAULT_SEED, DEFAULT_MAX_FRAMES, false).expect("defaults")
}

fn text(text: &str) -> UtteranceRequest {
    UtteranceRequest {
        text: Some(text.to_string()),
        ..UtteranceRequest::default()
    }
}

/// The bound is ten minutes of audio, whatever the frame rate constant
/// is spelled as.
#[test]
fn max_frames_bound_is_ten_minutes_of_audio() {
    let seconds = MAX_FRAMES_PER_REQUEST as f64 * SECONDS_PER_FRAME;
    assert!((seconds - 600.0).abs() < 1e-6, "{seconds}");
}

#[test]
fn absent_fields_inherit_the_defaults() {
    let resolved = text("hello")
        .resolve(&defaults(Some(default_voice())), RVQ)
        .expect("resolve");
    assert_eq!(resolved.text, "hello");
    assert_eq!(resolved.seed, DEFAULT_SEED);
    assert_eq!(resolved.max_frames, DEFAULT_MAX_FRAMES);
    assert_eq!(resolved.voice, Some(default_voice()));
    assert!(matches!(resolved.mode, DecodeMode::Sampled(_)));
}

#[test]
fn request_fields_override_the_defaults() {
    let request = UtteranceRequest {
        seed: Some(3),
        max_frames: Some(7),
        greedy: Some(true),
        ..text("hello")
    };
    let resolved = request.resolve(&defaults(None), RVQ).expect("resolve");
    assert_eq!(resolved.seed, 3);
    assert_eq!(resolved.max_frames, 7);
    assert!(matches!(resolved.mode, DecodeMode::Greedy));
}

/// `voice: -` is "no reference", distinct from an absent key.
#[test]
fn unconditioned_overrides_a_default_voice() {
    let request = UtteranceRequest {
        voice: Some(VoiceSelection::Unconditioned),
        ..text("hello")
    };
    let resolved = request
        .resolve(&defaults(Some(default_voice())), RVQ)
        .expect("resolve");
    assert!(resolved.voice.is_none());
    assert!(defaults(Some(default_voice())).has_voice());
}

#[test]
fn a_request_voice_file_is_read() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("voice.tokens");
    std::fs::write(&path, "1 2 3\n").expect("voice");
    let request = UtteranceRequest {
        voice: Some(VoiceSelection::File(path)),
        ..text("hello")
    };
    let resolved = request.resolve(&defaults(None), RVQ).expect("resolve");
    assert_eq!(resolved.voice.map(|codes| codes.nrows()), Some(1));
}

/// A request may not point the server at a FIFO or device to read.
#[test]
fn a_request_voice_that_is_not_a_regular_file_is_refused() {
    let dir = tempfile::tempdir().expect("tempdir");
    let request = UtteranceRequest {
        voice: Some(VoiceSelection::File(dir.path().to_path_buf())),
        ..text("hello")
    };
    let error = request.resolve(&defaults(None), RVQ).expect_err("dir");
    assert!(matches!(error, RequestError::Voice(_)), "{error}");
}

#[test]
fn missing_or_blank_text_is_refused() {
    for request in [UtteranceRequest::default(), text("   ")] {
        let error = request.resolve(&defaults(None), RVQ).expect_err("text");
        assert!(matches!(error, RequestError::MissingText));
    }
}

#[test]
fn max_frames_outside_the_bound_is_refused() {
    for requested in [0, MAX_FRAMES_PER_REQUEST + 1] {
        let request = UtteranceRequest {
            max_frames: Some(requested),
            ..text("hello")
        };
        let error = request.resolve(&defaults(None), RVQ).expect_err("bound");
        assert!(
            matches!(error, RequestError::MaxFramesOutOfRange { requested: r, .. } if r == requested),
            "{error}"
        );
    }
}

#[test]
fn defaults_refuse_an_out_of_bound_max_frames() {
    let error = UtteranceDefaults::new(None, 0, MAX_FRAMES_PER_REQUEST + 1, false)
        .expect_err("server default over the bound");
    assert!(error.to_string().contains("max-frames"), "{error}");
}

#[test]
fn file_selection_keeps_its_path() {
    let selection = VoiceSelection::File(PathBuf::from("/voices/a.tokens"));
    assert_ne!(selection, VoiceSelection::Unconditioned);
}
