//! `larql run --speak` — the model speaks the prompt.
//!
//! In speak mode the run target IS the speech model (MOSS-TTS-Realtime)
//! and the prompt is the text to synthesise: pure TTS, no chat LLM in
//! front. (The LLM-driven pipeline arrives when a chat model's token
//! stream feeds the same generation session.)
//!
//! Until funnel step 6 moves the model into the vindex, `model` is the
//! checkpoint's safetensors directory. The codec stays external
//! (`docs/tts-funnel.md` non-goals): audio tokens go out to a token
//! file, and a codec command — `--codec-cmd` or `$LARQL_MOSS_CODEC_CMD`,
//! with `{tokens}` / `{wav}` placeholders — turns them into a WAV.
//! Every stage is timed; the table at the end is the step-5 benchmark
//! surface (the budget that matters: 80 ms per frame).

use std::path::{Path, PathBuf};
use std::time::Instant;

use larql_inference::speech::resident::{
    LoadedSpeech, ResidentSpeech, ResidentSpeechError, ResolvedUtterance, SpeechBackend,
};
use larql_inference::speech::stream_timing::{analyze_stream, SECONDS_PER_FRAME};
use larql_inference::speech::token_rows::{read_token_rows, write_token_rows};

use super::run_cmd::RunArgs;

type BoxErr = Box<dyn std::error::Error>;

/// Environment fallback for `--codec-cmd`.
const CODEC_CMD_ENV: &str = "LARQL_MOSS_CODEC_CMD";
const TOKENS_PLACEHOLDER: &str = "{tokens}";
const WAV_PLACEHOLDER: &str = "{wav}";

/// Word a resident-model load refusal in the front end's own terms:
/// `verb` is the flag or subcommand the user typed. Shared with
/// `speak-serve`, which loads through the same `ResidentSpeech`.
pub(super) fn describe_load_error(verb: &str, error: ResidentSpeechError) -> BoxErr {
    match error {
        ResidentSpeechError::NotACheckpoint { dir } => format!(
            "{verb} expects the speech checkpoint's safetensors directory \
             (no config.json under {dir:?}); vindex residency is funnel step 6"
        )
        .into(),
        ResidentSpeechError::WrongFamily { expected, found } => {
            format!("{verb} supports {expected} models; this is {found:?}").into()
        }
        other => other.into(),
    }
}

pub fn run_speak(args: &RunArgs) -> Result<(), BoxErr> {
    const VERB: &str = "--speak";
    let model_dir = PathBuf::from(&args.model);
    ResidentSpeech::check_dir(&model_dir).map_err(|error| describe_load_error(VERB, error))?;
    let text = args
        .prompt
        .as_deref()
        .ok_or("--speak needs a prompt: the text to say")?;

    // ── Load ──
    // `--metal` routes the backbone through the default backend
    // composition (Metal + CPU fallback when built with the gpu
    // feature); the depth transformer stays on CPU either way for now.
    let backend = if args.metal {
        SpeechBackend::Default
    } else {
        SpeechBackend::Cpu
    };
    // `--speak` runs the MOSS-TTS-Realtime pipeline end to end (its
    // config, auxiliary weights and frame generator), so the loader
    // admits exactly the family that architecture declares.
    let LoadedSpeech {
        mut speech,
        load_seconds,
    } = ResidentSpeech::load_dir(&model_dir, backend)
        .map_err(|error| describe_load_error(VERB, error))?;
    eprintln!("loaded in {load_seconds:.1}s");

    // ── Prompt (voice-clone splice when --voice is given) ──
    let reference = args
        .voice
        .as_deref()
        .map(|path| read_token_rows(path, speech.config().rvq))
        .transpose()?;
    let utterance = ResolvedUtterance {
        text: text.to_string(),
        voice: reference,
        seed: args.seed,
        max_frames: args.max_frames,
        mode: ResolvedUtterance::mode_for(args.greedy),
    };
    let prepared = speech.prepare(&utterance)?;
    let prompt = &prepared.prompt;
    eprintln!(
        "prompt: {} rows ({}), {} text ids queued after the lead",
        prompt.prefill_matrix.nrows(),
        match prepared.voice_frames {
            Some(frames) => format!("voice reference {frames} frames"),
            None => "no voice reference".to_string(),
        },
        prompt.text_queue.len(),
    );

    // ── Generate, timing every frame ──
    if args.q4 {
        let seconds = speech.quantize_q4()?;
        eprintln!("FFNs + attention projections quantised to Q4_K in {seconds:.1}s");
    }
    // With LARQL_PHASE_TIMING set, snapshot the accumulated phase split
    // at first frame — bounding it to prefill + one depth frame, the
    // TTFA-relevant region.
    let mut phase_split: Vec<(&'static str, f64)> = Vec::new();
    let spoken = speech.generate(&prepared, |index, _codes| {
        if index == 0 {
            phase_split = larql_compute::phase_timing::snapshot_and_reset();
        }
        if (index + 1) % 25 == 0 {
            eprintln!(
                "  {} frames ({:.1}s audio)…",
                index + 1,
                (index + 1) as f64 * SECONDS_PER_FRAME
            );
        }
    })?;
    let generation = &spoken.generation;
    let generate_seconds = spoken.generate_seconds;
    let frame_instants = &spoken.frame_instants;
    let emitted = spoken.emitted();

    // ── Emit tokens; codec; optional playback ──
    let wav_path = args
        .speech_out
        .clone()
        .unwrap_or_else(|| PathBuf::from("speech.wav"));
    let tokens_path = wav_path.with_extension("tokens.txt");
    write_token_rows(&tokens_path, emitted)?;
    eprintln!("audio tokens -> {}", tokens_path.display());

    let codec_cmd = args
        .codec_cmd
        .clone()
        .or_else(|| std::env::var(CODEC_CMD_ENV).ok());
    let mut codec_seconds = None;
    match codec_cmd {
        Some(template) => {
            let codec_start = Instant::now();
            run_codec(&template, &tokens_path, &wav_path)?;
            codec_seconds = Some(codec_start.elapsed().as_secs_f64());
            eprintln!("wav -> {}", wav_path.display());
            if args.play {
                std::process::Command::new("afplay")
                    .arg(&wav_path)
                    .status()?;
            }
        }
        None => eprintln!(
            "no codec command (--codec-cmd or ${CODEC_CMD_ENV}); tokens written, wav skipped"
        ),
    }

    // ── The step-5 benchmark table ──
    let frames = generation.frames.len();
    let audio_seconds = emitted.len() as f64 * SECONDS_PER_FRAME;
    let mut frame_durations: Vec<f64> = frame_instants
        .windows(2)
        .map(|pair| pair[1] - pair[0])
        .collect();
    frame_durations.sort_by(f64::total_cmp);
    let percentile = |p: f64| -> f64 {
        let rank = ((frame_durations.len() as f64 - 1.0) * p / 100.0).round() as usize;
        frame_durations[rank]
    };
    println!(
        "\nframes                {frames} ({audio_seconds:.2}s audio, eos={})",
        generation.eos_at.is_some()
    );
    println!("model load            {load_seconds:.2}s");
    println!(
        "first frame (TTFA)    {:.0} ms after generation start",
        frame_instants[0] * 1000.0
    );
    println!(
        "generation            {generate_seconds:.2}s ({:.2} frames/s)",
        frames as f64 / generate_seconds
    );
    println!(
        "realtime factor       {:.2}x (1.0 = keeps up with playback)",
        audio_seconds / generate_seconds
    );
    if !frame_durations.is_empty() {
        println!(
            "frame compute         p50 {:.0} ms | p95 {:.0} ms | max {:.0} ms (budget {:.0} ms)",
            percentile(50.0) * 1000.0,
            percentile(95.0) * 1000.0,
            frame_durations.last().unwrap() * 1000.0,
            SECONDS_PER_FRAME * 1000.0
        );
    }
    // The step-5 streaming measurements: what a playback clock at the
    // frame rate would have experienced against these arrival times.
    if let Some(report) = analyze_stream(frame_instants, SECONDS_PER_FRAME) {
        println!(
            "stream                min stable pre-buffer {:.0} ms | cold-start underruns {}",
            report.min_stable_prebuffer_seconds * 1000.0,
            report.cold_start_underruns
        );
        println!(
            "buffer                {:+.0} ms audio per second of playback | occupancy p50 {:.0} ms | p95 {:.0} ms",
            report.buffer_growth_per_second * 1000.0,
            report.occupancy_p50_seconds * 1000.0,
            report.occupancy_p95_seconds * 1000.0
        );
    }
    // Stage split: where a frame's milliseconds actually go.
    let stages = &generation.stage_timings;
    if !stages.is_empty() {
        let mut backbone: Vec<f64> = stages
            .iter()
            .map(|s| s.backbone_seconds)
            .filter(|&s| s > 0.0)
            .collect();
        let mut depth: Vec<f64> = stages.iter().map(|s| s.depth_seconds).collect();
        backbone.sort_by(f64::total_cmp);
        depth.sort_by(f64::total_cmp);
        let mid = |v: &[f64]| v[v.len() / 2] * 1000.0;
        println!(
            "prefill               {:.2}s ({} rows)",
            generation.prefill_seconds,
            prompt.prefill_matrix.nrows()
        );
        if !backbone.is_empty() {
            println!(
                "  backbone step       p50 {:.0} ms | max {:.0} ms per frame",
                mid(&backbone),
                backbone.last().unwrap() * 1000.0
            );
        }
        println!(
            "  depth (16 micro)    p50 {:.0} ms | max {:.0} ms per frame",
            mid(&depth),
            depth.last().unwrap() * 1000.0
        );
    }
    if let Some(seconds) = codec_seconds {
        println!("codec decode          {seconds:.2}s (external, includes model load)");
    }
    if !phase_split.is_empty() {
        let accounted: f64 = phase_split.iter().map(|(_, s)| s).sum();
        println!(
            "\nprefill phase split   ({} set; prefill + depth frame 0; {:.0} ms accounted)",
            larql_compute::phase_timing::ENV_VAR,
            accounted * 1000.0
        );
        phase_split.sort_by(|a, b| b.1.total_cmp(&a.1));
        for (name, seconds) in &phase_split {
            println!("  {name:<22}{:6.0} ms", seconds * 1000.0);
        }
    }
    Ok(())
}

fn run_codec(template: &str, tokens: &Path, wav: &Path) -> Result<(), BoxErr> {
    if !template.contains(TOKENS_PLACEHOLDER) || !template.contains(WAV_PLACEHOLDER) {
        return Err(format!(
            "codec command must contain {TOKENS_PLACEHOLDER} and {WAV_PLACEHOLDER}"
        )
        .into());
    }
    let command = template
        .replace(TOKENS_PLACEHOLDER, &tokens.display().to_string())
        .replace(WAV_PLACEHOLDER, &wav.display().to_string());
    let status = std::process::Command::new("sh")
        .arg("-c")
        .arg(&command)
        .status()?;
    if !status.success() {
        return Err(format!("codec command failed ({status}): {command}").into());
    }
    Ok(())
}
