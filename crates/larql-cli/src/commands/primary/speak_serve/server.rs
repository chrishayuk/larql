//! `larql speak-serve`: load the resident model, then serve request
//! blocks from stdin or a `--listen` FIFO, strictly in sequence.
//!
//! ## Protocol
//!
//! One request is a block of `key: value` header lines terminated by a
//! blank line (or EOF). `text:` is the only required key:
//!
//! ```text
//! text: Good evening Sam.
//! voice: /path/to/jarvis.tokens
//! tokens: /path/to/out.tokens.txt
//! stream: /path/to/frames.fifo
//! seed: 5
//! max-frames: 200
//! greedy: false
//! reply: /path/to/reply.fifo
//!
//! ```
//!
//! Every key except `text:` is optional and falls back to the flag given
//! at startup, though a request needs `tokens:` or `stream:` (or both) to
//! have somewhere to put its frames. A key may appear once per block.
//! `voice: -` forces the unconditioned voice for one request even when a
//! default voice is loaded. The reply is a single line — `ok frames=N
//! audio=Ns gen=Ns first_frame=Nms` or `err <message>` — written to
//! `reply:` when given, else to stdout.
//!
//! `stream:` is the live path: each frame's ids are written to that FIFO
//! and flushed the moment the frame exists, so a player can start sounding
//! while the rest of the utterance is still generating. Closing the FIFO
//! is the end-of-utterance signal. `tokens:` may be given alongside it to
//! keep the file artifact as well.
//!
//! With `--listen <fifo>` the server reads requests from a FIFO, reopening
//! after each client closes; without it, from stdin. One model, one
//! utterance at a time; a failing request is reported and the server
//! stays up. Concurrent writers and the threat model are documented in
//! [`super::protocol`] and [`super::fifo`].
//!
//! ## Portability
//!
//! Requests on stdin and `tokens:` output work anywhere. `--listen`,
//! `reply:` and `stream:` are Unix-only and refuse with a message naming
//! the portable alternative elsewhere.

use std::io::{BufReader, BufWriter, Write};
use std::path::Path;

use larql_inference::speech::resident::{
    validate_max_frames, LoadedSpeech, ResidentSpeech, SpeechBackend, UtteranceDefaults,
};
use larql_inference::speech::token_rows::{format_token_rows, read_token_rows};

use super::args::SpeakServeArgs;
use super::fifo::{self, CLIENT_OPEN_WAIT};
use super::protocol::{drain, write_frame_line, WireRequest};
use super::report;
use crate::commands::primary::run_cmd_speak::describe_load_error;

type BoxErr = Box<dyn std::error::Error>;

/// The verb named in front-door errors.
const VERB: &str = "speak-serve";

pub fn run(args: SpeakServeArgs) -> Result<(), BoxErr> {
    // Refuse a bad default or listen path before paying for the load.
    validate_max_frames(args.max_frames)?;
    if let Some(listen) = &args.listen {
        fifo::ensure_listen_fifo(listen)?;
    }
    let backend = if args.metal {
        SpeechBackend::Default
    } else {
        SpeechBackend::Cpu
    };
    let model_dir = Path::new(&args.model);
    let LoadedSpeech {
        mut speech,
        load_seconds,
    } = ResidentSpeech::load_dir(model_dir, backend)
        .map_err(|error| describe_load_error(VERB, error))?;
    let quant_seconds = if args.q4 {
        Some(speech.quantize_q4()?)
    } else {
        None
    };
    // The default voice is the operator's own path, read once here.
    let default_voice = args
        .voice
        .as_deref()
        .map(|path| read_token_rows(path, speech.config().rvq))
        .transpose()?;
    let defaults = UtteranceDefaults::new(default_voice, args.seed, args.max_frames, args.greedy)?;
    eprintln!(
        "{}",
        report::ready_line(load_seconds, quant_seconds, args.voice.as_deref())
    );

    let mut serve = |request: WireRequest| serve_one(&speech, &defaults, request);
    let mut reply = deliver;
    match &args.listen {
        Some(listen) => {
            eprintln!("listening on {}", listen.display());
            // Each client opens, writes one request block, closes. The
            // read side sees EOF and reopens for the next one; opening a
            // FIFO for reading blocks until a writer arrives, so this loop
            // idles without spinning.
            loop {
                let file = fifo::open_listen(listen)?;
                drain(BufReader::new(file), &mut serve, &mut reply);
            }
        }
        None => {
            eprintln!("reading requests from stdin");
            drain(BufReader::new(std::io::stdin()), &mut serve, &mut reply);
            Ok(())
        }
    }
}

/// Synthesise one request against the resident model and return its
/// reply line.
fn serve_one(
    speech: &ResidentSpeech,
    defaults: &UtteranceDefaults,
    request: WireRequest,
) -> Result<String, BoxErr> {
    let WireRequest {
        utterance,
        tokens,
        stream,
        reply: _,
    } = request;
    let utterance = utterance.resolve(defaults, speech.config().rvq)?;
    if tokens.is_none() && stream.is_none() {
        return Err("request needs tokens: (a file) or stream: (a live FIFO), or both".into());
    }
    if let Some(path) = &tokens {
        // Refuse before generating, not after.
        fifo::check_tokens_target(path)?;
    }
    let prepared = speech.prepare(&utterance)?;

    // Live mode: frames go over as they are produced, so playback can
    // start while the rest is still generating.
    let mut live = stream
        .as_deref()
        .map(|path| fifo::open_client_end(path, CLIENT_OPEN_WAIT).map(BufWriter::new))
        .transpose()?;
    let mut live_error: Option<std::io::Error> = None;
    let spoken = speech.generate(&prepared, |_index, codes| {
        if live_error.is_none() {
            if let Some(out) = live.as_mut() {
                if let Err(error) = write_frame_line(out, codes) {
                    live_error = Some(error);
                }
            }
        }
    });
    // Closing the writer is the player's end-of-utterance signal: it reads
    // to EOF, so there is no in-band terminator to confuse with a frame.
    drop(live);
    if let Some(error) = live_error {
        return Err(format!("live stream write failed: {error}").into());
    }
    let spoken = spoken?;
    if let Some(path) = &tokens {
        fifo::write_tokens_file(path, &format_token_rows(spoken.emitted()))?;
    }
    for line in report::utterance_log(
        &utterance.text,
        prepared.prompt.prefill_matrix.nrows(),
        &spoken,
    ) {
        eprintln!("{line}");
    }
    Ok(report::ok_line(&spoken, tokens.as_deref()))
}

/// Deliver one reply line to the client's `reply:` end, or stdout when
/// the request named none. Failures are logged; the server stays up.
fn deliver(reply_to: Option<&Path>, line: &str) {
    if line.starts_with("err ") {
        eprintln!("{VERB}: {line}");
    }
    let delivered = match reply_to {
        Some(path) => fifo::send_reply(path, line, CLIENT_OPEN_WAIT),
        None => {
            let mut out = std::io::stdout();
            writeln!(out, "{line}")
                .and_then(|()| out.flush())
                .map_err(Into::into)
        }
    };
    if let Err(error) = delivered {
        eprintln!("{VERB}: could not deliver reply: {error}");
    }
}
