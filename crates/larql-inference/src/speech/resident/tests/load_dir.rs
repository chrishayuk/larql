use crate::speech::resident::{ResidentSpeech, ResidentSpeechError, SpeechBackend};

/// A path without `config.json` is refused before any weight is read.
#[test]
fn load_dir_refuses_a_directory_without_config() {
    let dir = tempfile::tempdir().expect("tempdir");
    let error = ResidentSpeech::load_dir(dir.path(), SpeechBackend::Cpu)
        .err()
        .expect("no config.json");
    assert!(
        matches!(error, ResidentSpeechError::NotACheckpoint { .. }),
        "{error}"
    );
    assert!(error.to_string().contains("no config.json"), "{error}");
}

/// With a config but no weights, the safetensors loader's error comes
/// through unchanged.
#[test]
fn load_dir_reports_missing_weights() {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(dir.path().join("config.json"), "{}").expect("config");
    let error = ResidentSpeech::load_dir(dir.path(), SpeechBackend::Cpu)
        .err()
        .expect("no weights");
    assert!(matches!(error, ResidentSpeechError::Model(_)), "{error}");
}
