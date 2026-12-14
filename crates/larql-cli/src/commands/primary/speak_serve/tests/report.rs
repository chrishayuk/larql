use std::path::Path;

use larql_inference::speech::moss_realtime::{FrameStages, MossGeneration};
use larql_inference::speech::resident::SpokenUtterance;

use super::super::report::{ok_line, ready_line, stage_split, truncate, utterance_log};

fn stages() -> Vec<FrameStages> {
    vec![
        // Frame 0 rides the prefill, so its backbone time is absent (0.0)
        // and must not drag the median down.
        FrameStages {
            backbone_seconds: 0.0,
            depth_seconds: 0.030,
        },
        FrameStages {
            backbone_seconds: 0.012,
            depth_seconds: 0.032,
        },
        FrameStages {
            backbone_seconds: 0.014,
            depth_seconds: 0.034,
        },
    ]
}

/// Three frames, the last one EOS: two emitted (0.16 s of audio).
fn spoken() -> SpokenUtterance {
    SpokenUtterance {
        generation: MossGeneration {
            frames: vec![vec![1, 2], vec![3, 4], vec![5, 6]],
            eos_at: Some(2),
            prefill_seconds: 0.5,
            stage_timings: stages(),
        },
        generate_seconds: 1.0,
        frame_instants: vec![0.25, 0.5, 1.0],
    }
}

#[test]
fn ready_line_names_what_was_paid() {
    let line = ready_line(26.04, Some(3.01), Some(Path::new("/v/jarvis.tokens")));
    assert_eq!(
        line,
        "speak-serve ready: model load 26.0s, Q4_K quantisation 3.0s, \
         default voice /v/jarvis.tokens — paid once"
    );
    assert_eq!(
        ready_line(1.0, None, None),
        "speak-serve ready: model load 1.0s, unconditioned by default — paid once"
    );
}

#[test]
fn ok_line_is_the_parseable_reply() {
    assert_eq!(
        ok_line(&spoken(), Some(Path::new("/out/a.tokens.txt"))),
        "ok frames=2 audio=0.16s gen=1.00s first_frame=250ms tokens=/out/a.tokens.txt"
    );
    assert_eq!(
        ok_line(&spoken(), None),
        "ok frames=2 audio=0.16s gen=1.00s first_frame=250ms"
    );
}

#[test]
fn utterance_log_splits_prefill_from_steady_state() {
    let [summary, detail] = utterance_log("Good evening.", 42, &spoken());
    assert_eq!(
        summary,
        "spoke 2 frames (0.16s audio) in 1.00s (0.16x realtime end-to-end): Good evening."
    );
    // Steady: (1.0 - 0.5) s over 2 frames = 250 ms/frame, 0.32x realtime.
    assert_eq!(
        detail,
        "  first frame 250 ms | prefill 0.50s (42 rows) | steady 250 ms/frame (0.32x realtime) \
         | backbone p50 14 ms | depth p50 32 ms"
    );
}

#[test]
fn stage_split_is_blank_without_stages() {
    assert_eq!(stage_split(&[]), "");
}

#[test]
fn stage_split_reports_medians_in_milliseconds() {
    assert_eq!(
        stage_split(&stages()),
        " | backbone p50 14 ms | depth p50 32 ms"
    );
}

#[test]
fn stage_split_is_blank_when_a_stage_never_recorded() {
    assert_eq!(stage_split(&stages()[..1]), "");
}

/// A NaN stage time is dropped rather than compared (the old
/// `partial_cmp(..).expect` would have panicked on it).
#[test]
fn stage_split_survives_a_nan() {
    let mut with_nan = stages();
    with_nan[1].depth_seconds = f64::NAN;
    assert!(stage_split(&with_nan).starts_with(" | backbone p50"));
}

#[test]
fn truncate_leaves_short_text_alone() {
    assert_eq!(truncate("Good evening.", 60), "Good evening.");
}

#[test]
fn truncate_marks_what_it_cut() {
    assert_eq!(truncate("abcdef", 3), "abc…");
}

/// Counts characters, not bytes — a byte slice would panic here.
#[test]
fn truncate_is_multibyte_safe() {
    assert_eq!(truncate("héllo wörld", 4), "héll…");
}
