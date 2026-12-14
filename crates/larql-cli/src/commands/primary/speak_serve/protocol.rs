//! The request protocol: `key: value` header blocks terminated by a blank
//! line (or EOF), parsed into a [`WireRequest`] and drained one block at a
//! time.
//!
//! The utterance half of a request ([`UtteranceRequest`]) belongs to the
//! inference crate; the transport half — `tokens:`, `stream:`, `reply:`,
//! where frames and the reply go — stays here.
//!
//! ## Concurrent writers
//!
//! The listen FIFO is one byte stream. Two clients writing at once can
//! interleave their blocks: a pipe write is atomic only up to `PIPE_BUF`
//! bytes (512 on macOS, 4096 on Linux). A client should therefore send its
//! whole block in a single `write` within that size, or serialise with
//! other clients (e.g. `flock` on a lock file). Interleaving is detected
//! rather than trusted: a block that repeats a key — the usual shape of
//! two blocks run together — is refused, as is a line that is not
//! `key: value`, and neither is served.

use std::io::{BufRead, Read, Write};
use std::path::{Path, PathBuf};

use larql_inference::speech::resident::{UtteranceRequest, VoiceSelection};
use larql_inference::speech::token_rows::format_frame_line;

type BoxErr = Box<dyn std::error::Error>;

/// Sentinel for `voice:` meaning "no voice reference this request".
pub(super) const UNCONDITIONED: &str = "-";

/// The longest request line accepted. A request is a handful of short
/// headers; this bounds what one malformed or hostile line can make the
/// server buffer.
pub(super) const MAX_REQUEST_LINE_BYTES: usize = 64 * 1024;

/// One request as it arrived on the wire.
#[derive(Debug, Default)]
pub(super) struct WireRequest {
    pub utterance: UtteranceRequest,
    pub tokens: Option<PathBuf>,
    pub stream: Option<PathBuf>,
    pub reply: Option<PathBuf>,
}

/// Fill `slot` once; a second value for the same key is refused.
fn set_once<T>(slot: &mut Option<T>, key: &str, value: T) -> Result<(), BoxErr> {
    if slot.is_some() {
        return Err(format!(
            "duplicate key {key:?} — two requests may have interleaved on the listen FIFO"
        )
        .into());
    }
    *slot = Some(value);
    Ok(())
}

fn parse_flag(key: &str, value: &str) -> Result<bool, BoxErr> {
    match value {
        "1" | "true" | "yes" => Ok(true),
        "0" | "false" | "no" => Ok(false),
        other => Err(format!("{key}: expected true/false, got {other:?}").into()),
    }
}

impl WireRequest {
    /// Absorb one `key: value` line. Unknown keys are an error rather
    /// than a silent no-op: a typo'd `voise:` would otherwise synthesise
    /// the wrong voice and look like a model bug.
    pub(super) fn absorb(&mut self, line: &str) -> Result<(), BoxErr> {
        let (key, value) = line
            .split_once(':')
            .ok_or_else(|| format!("malformed header line (want `key: value`): {line:?}"))?;
        let (key, value) = (key.trim(), value.trim());
        if value.is_empty() {
            return Err(format!("empty value for {key:?}").into());
        }
        let utterance = &mut self.utterance;
        match key {
            "text" => set_once(&mut utterance.text, key, value.to_string()),
            "voice" => {
                let selection = match value {
                    UNCONDITIONED => VoiceSelection::Unconditioned,
                    path => VoiceSelection::File(PathBuf::from(path)),
                };
                set_once(&mut utterance.voice, key, selection)
            }
            "seed" => set_once(&mut utterance.seed, key, value.parse()?),
            "max-frames" => set_once(&mut utterance.max_frames, key, value.parse()?),
            "greedy" => set_once(&mut utterance.greedy, key, parse_flag(key, value)?),
            "tokens" => set_once(&mut self.tokens, key, PathBuf::from(value)),
            "stream" => set_once(&mut self.stream, key, PathBuf::from(value)),
            "reply" => set_once(&mut self.reply, key, PathBuf::from(value)),
            other => Err(format!("unknown request key {other:?}").into()),
        }
    }
}

/// One line off the wire.
enum Line {
    Text(String),
    /// Over [`MAX_REQUEST_LINE_BYTES`]; the rest of it was discarded.
    TooLong,
    NotUtf8,
    Eof,
}

/// Read one line of at most `limit` bytes.
fn read_line<R: BufRead>(reader: &mut R, limit: usize) -> std::io::Result<Line> {
    let mut buffer = Vec::new();
    let bound = limit as u64 + 1;
    let read = reader.by_ref().take(bound).read_until(b'\n', &mut buffer)?;
    if read == 0 {
        return Ok(Line::Eof);
    }
    if buffer.last() != Some(&b'\n') && buffer.len() > limit {
        // Discard to the end of the over-long line, a bounded chunk at a
        // time.
        loop {
            buffer.clear();
            let read = reader.by_ref().take(bound).read_until(b'\n', &mut buffer)?;
            if read == 0 || buffer.last() == Some(&b'\n') {
                return Ok(Line::TooLong);
            }
        }
    }
    match String::from_utf8(buffer) {
        Ok(text) => Ok(Line::Text(text)),
        Err(_) => Ok(Line::NotUtf8),
    }
}

/// Read request blocks until EOF, serving each one and handing its reply
/// line to `reply(reply_to, line)`. A malformed block is answered with
/// `err …` and not served; a failing request is answered the same way.
/// Neither stops the drain.
pub(super) fn drain<R: BufRead>(
    mut reader: R,
    serve: &mut dyn FnMut(WireRequest) -> Result<String, BoxErr>,
    reply: &mut dyn FnMut(Option<&Path>, &str),
) {
    let mut request = WireRequest::default();
    let mut pending = false;
    let mut malformed: Option<String> = None;

    let mut settle = |request: &mut WireRequest, malformed: &mut Option<String>| {
        let taken = std::mem::take(request);
        let reply_to = taken.reply.clone();
        let line = match malformed.take() {
            Some(error) => format!("err {error}"),
            None => match serve(taken) {
                Ok(line) => line,
                Err(error) => format!("err {error}"),
            },
        };
        reply(reply_to.as_deref(), &line);
    };

    loop {
        let line = match read_line(&mut reader, MAX_REQUEST_LINE_BYTES) {
            Ok(Line::Eof) => break,
            Ok(Line::Text(line)) => line.trim_end_matches(['\n', '\r']).to_string(),
            Ok(Line::TooLong) => {
                pending = true;
                malformed.get_or_insert_with(|| {
                    format!("request line longer than {MAX_REQUEST_LINE_BYTES} bytes")
                });
                continue;
            }
            Ok(Line::NotUtf8) => {
                pending = true;
                malformed.get_or_insert_with(|| "request line is not UTF-8".to_string());
                continue;
            }
            Err(error) => {
                eprintln!("speak-serve: read failed: {error}");
                break;
            }
        };
        if line.trim().is_empty() {
            if pending {
                settle(&mut request, &mut malformed);
                pending = false;
            }
            continue;
        }
        pending = true;
        // Keep parsing the block after a bad line so `reply:` is still
        // picked up — the client is waiting on that FIFO either way.
        if let Err(error) = request.absorb(&line) {
            malformed.get_or_insert_with(|| error.to_string());
        }
    }
    if pending {
        settle(&mut request, &mut malformed);
    }
}

/// One frame as a token-row line, flushed on the spot — a frame sitting in
/// a buffer is silence the player could have been decoding.
pub(super) fn write_frame_line(out: &mut impl Write, codes: &[u32]) -> std::io::Result<()> {
    writeln!(out, "{}", format_frame_line(codes))?;
    out.flush()
}
