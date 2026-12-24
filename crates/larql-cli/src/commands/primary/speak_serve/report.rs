//! What the server says: the one-line reply a client parses, and the
//! stderr lines an operator reads. Pure formatting over the inference
//! crate's [`SpokenUtterance`], so every number here is unit-tested.

use std::path::Path;

use larql_inference::speech::moss_realtime::FrameStages;
use larql_inference::speech::resident::SpokenUtterance;
use larql_inference::speech::stream_timing::SECONDS_PER_FRAME;

/// Characters of the utterance text echoed into the log line.
const LOGGED_TEXT_CHARS: usize = 60;
/// Seconds to milliseconds.
const MS_PER_SECOND: f64 = 1000.0;

/// The startup line, printed once the bill is paid.
pub(super) fn ready_line(
    load_seconds: f64,
    quant_seconds: Option<f64>,
    voice: Option<&Path>,
) -> String {
    format!(
        "speak-serve ready: model load {load_seconds:.1}s{}, {} — paid once",
        match quant_seconds {
            Some(seconds) => format!(", Q4_K quantisation {seconds:.1}s"),
            None => String::new(),
        },
        match voice {
            Some(path) => format!("default voice {}", path.display()),
            None => "unconditioned by default".to_string(),
        },
    )
}

/// The reply a client parses:
/// `ok frames=N audio=Ns gen=Ns first_frame=Nms[ tokens=PATH]`.
pub(super) fn ok_line(spoken: &SpokenUtterance, tokens: Option<&Path>) -> String {
    format!(
        "ok frames={} audio={:.2}s gen={:.2}s first_frame={:.0}ms{}",
        spoken.emitted().len(),
        spoken.audio_seconds(),
        spoken.generate_seconds,
        spoken.first_frame_seconds().unwrap_or(0.0) * MS_PER_SECOND,
        match tokens {
            Some(path) => format!(" tokens={}", path.display()),
            None => String::new(),
        },
    )
}

/// The two stderr lines for a served utterance. Steady-state rate is the
/// number that decides whether streaming playback keeps up, and it is not
/// the end-to-end rate: prefill is a fixed cost a short utterance
/// amortises badly. Both are reported, plus the per-frame split.
pub(super) fn utterance_log(
    text: &str,
    prefill_rows: usize,
    spoken: &SpokenUtterance,
) -> [String; 2] {
    let generation = &spoken.generation;
    let audio_seconds = spoken.audio_seconds();
    let generate_seconds = spoken.generate_seconds.max(f64::MIN_POSITIVE);
    let steady_seconds =
        (spoken.generate_seconds - generation.prefill_seconds).max(f64::MIN_POSITIVE);
    let steady_frames = generation.frames.len().saturating_sub(1);
    [
        format!(
            "spoke {} frames ({audio_seconds:.2}s audio) in {:.2}s \
             ({:.2}x realtime end-to-end): {}",
            spoken.emitted().len(),
            spoken.generate_seconds,
            audio_seconds / generate_seconds,
            truncate(text, LOGGED_TEXT_CHARS),
        ),
        format!(
            "  first frame {:.0} ms | prefill {:.2}s ({prefill_rows} rows) | steady {:.0} ms/frame \
             ({:.2}x realtime){}",
            spoken.first_frame_seconds().unwrap_or(0.0) * MS_PER_SECOND,
            generation.prefill_seconds,
            steady_seconds / steady_frames.max(1) as f64 * MS_PER_SECOND,
            steady_frames as f64 * SECONDS_PER_FRAME / steady_seconds,
            stage_split(&generation.stage_timings),
        ),
    ]
}

/// ` | backbone p50 N ms | depth p50 N ms` — where a frame's time goes.
/// Empty when either stage was never recorded.
pub(super) fn stage_split(stages: &[FrameStages]) -> String {
    let median = |mut values: Vec<f64>| -> Option<f64> {
        // Frame 0 rides the prefill, so its backbone time is absent (0.0)
        // and must not drag the median down.
        values.retain(|&seconds| seconds > 0.0);
        if values.is_empty() {
            return None;
        }
        values.sort_by(f64::total_cmp);
        Some(values[values.len() / 2] * MS_PER_SECOND)
    };
    let backbone = median(stages.iter().map(|s| s.backbone_seconds).collect());
    let depth = median(stages.iter().map(|s| s.depth_seconds).collect());
    match (backbone, depth) {
        (Some(backbone), Some(depth)) => {
            format!(" | backbone p50 {backbone:.0} ms | depth p50 {depth:.0} ms")
        }
        _ => String::new(),
    }
}

/// At most `limit` characters of `text`, marked with `…` when cut.
pub(super) fn truncate(text: &str, limit: usize) -> String {
    let trimmed: String = text.chars().take(limit).collect();
    if trimmed.chars().count() < text.chars().count() {
        format!("{trimmed}…")
    } else {
        trimmed
    }
}
