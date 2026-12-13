use std::cell::RefCell;
use std::io::BufReader;
use std::path::{Path, PathBuf};

use larql_inference::speech::resident::VoiceSelection;

use super::super::protocol::{
    drain, write_frame_line, WireRequest, MAX_REQUEST_LINE_BYTES, UNCONDITIONED,
};

type BoxErr = Box<dyn std::error::Error>;

/// Run `drain` over a canned request stream with a server that always
/// succeeds. Returns the text of every request that reached the server
/// and every `(reply_to, line)` delivered.
fn drained_bytes(input: &[u8]) -> (Vec<String>, Vec<(Option<PathBuf>, String)>) {
    let seen = RefCell::new(Vec::new());
    let mut replies = Vec::new();
    let mut serve = |request: WireRequest| -> Result<String, BoxErr> {
        seen.borrow_mut()
            .push(request.utterance.text.clone().unwrap_or_default());
        Ok("ok frames=1".to_string())
    };
    let mut reply = |to: Option<&Path>, line: &str| {
        replies.push((to.map(Path::to_path_buf), line.to_string()));
    };
    drain(BufReader::new(input), &mut serve, &mut reply);
    (seen.into_inner(), replies)
}

fn drained(input: &str) -> Vec<String> {
    drained_bytes(input.as_bytes()).0
}

#[test]
fn absorb_fills_every_known_key() {
    let mut request = WireRequest::default();
    for line in [
        "text: Good evening Sam.",
        "voice: /voices/jarvis.tokens",
        "tokens: /out/frames.txt",
        "stream: /out/frames.fifo",
        "seed: 5",
        "max-frames: 200",
        "greedy: true",
        "reply: /out/reply.fifo",
    ] {
        request.absorb(line).expect("known key");
    }
    let utterance = &request.utterance;
    assert_eq!(utterance.text.as_deref(), Some("Good evening Sam."));
    assert_eq!(
        utterance.voice,
        Some(VoiceSelection::File(PathBuf::from("/voices/jarvis.tokens")))
    );
    assert_eq!(utterance.seed, Some(5));
    assert_eq!(utterance.max_frames, Some(200));
    assert_eq!(utterance.greedy, Some(true));
    assert_eq!(request.tokens, Some(PathBuf::from("/out/frames.txt")));
    assert_eq!(request.stream, Some(PathBuf::from("/out/frames.fifo")));
    assert_eq!(request.reply, Some(PathBuf::from("/out/reply.fifo")));
}

/// The whole point of rejecting unknown keys: a typo'd `voise:` must not
/// be silently dropped, or it synthesises the default voice and looks
/// like a model bug.
#[test]
fn absorb_rejects_an_unknown_key() {
    let error = WireRequest::default()
        .absorb("voise: /voices/jarvis.tokens")
        .expect_err("typo must not be a silent no-op");
    assert!(error.to_string().contains("voise"), "{error}");
}

#[test]
fn absorb_rejects_a_line_without_a_colon() {
    let error = WireRequest::default()
        .absorb("text is missing its colon")
        .expect_err("header lines are `key: value`");
    assert!(error.to_string().contains("malformed"), "{error}");
}

#[test]
fn absorb_rejects_an_unparseable_number() {
    assert!(WireRequest::default().absorb("seed: soon").is_err());
    assert!(WireRequest::default().absorb("max-frames: lots").is_err());
}

#[test]
fn absorb_rejects_an_empty_value() {
    let error = WireRequest::default()
        .absorb("tokens:   ")
        .expect_err("empty path");
    assert!(error.to_string().contains("empty value"), "{error}");
}

/// A repeated key is how two interleaved requests usually look; it is
/// refused rather than letting the second value win.
#[test]
fn absorb_rejects_a_duplicate_key() {
    let mut request = WireRequest::default();
    request.absorb("text: one").expect("first");
    let error = request.absorb("text: two").expect_err("duplicate");
    assert!(error.to_string().contains("interleaved"), "{error}");
    assert_eq!(request.utterance.text.as_deref(), Some("one"));
}

#[test]
fn absorb_trims_around_the_separator() {
    let mut request = WireRequest::default();
    request
        .absorb("  text  :   Good evening.  ")
        .expect("trimmed");
    assert_eq!(request.utterance.text.as_deref(), Some("Good evening."));
}

/// `voice: -` must survive parsing as "explicitly unconditioned", distinct
/// from an absent key (inherit the server default).
#[test]
fn absorb_keeps_the_unconditioned_sentinel() {
    let mut request = WireRequest::default();
    request
        .absorb(&format!("voice: {UNCONDITIONED}"))
        .expect("sentinel");
    assert_eq!(request.utterance.voice, Some(VoiceSelection::Unconditioned));
    assert!(WireRequest::default().utterance.voice.is_none());
}

#[test]
fn absorb_reads_greedy_as_a_strict_flag() {
    for (value, expected) in [
        ("1", true),
        ("true", true),
        ("yes", true),
        ("0", false),
        ("false", false),
        ("no", false),
    ] {
        let mut request = WireRequest::default();
        request.absorb(&format!("greedy: {value}")).expect("flag");
        assert_eq!(request.utterance.greedy, Some(expected), "{value}");
    }
    // A typo is an error, not a silent `false`.
    assert!(WireRequest::default().absorb("greedy: tru").is_err());
}

#[test]
fn drain_settles_one_block_per_blank_line() {
    assert_eq!(
        drained("text: first\n\ntext: second\n\n"),
        ["first", "second"]
    );
}

#[test]
fn drain_settles_a_trailing_block_at_eof() {
    // No terminating blank line — EOF ends the block instead.
    assert_eq!(drained("text: only\n"), ["only"]);
    assert_eq!(drained("text: no newline"), ["no newline"]);
}

#[test]
fn drain_ignores_runs_of_blank_lines_and_crlf() {
    assert_eq!(drained("\n\ntext: first\r\n\r\n\n\n"), ["first"]);
}

#[test]
fn drain_does_not_serve_a_malformed_block() {
    let (served, replies) = drained_bytes(b"voise: typo\ntext: unheard\n\n");
    assert!(served.is_empty());
    assert_eq!(replies.len(), 1);
    assert!(
        replies[0].1.starts_with("err unknown request key"),
        "{replies:?}"
    );
}

/// The reply still goes to the block's `reply:` even when an earlier line
/// was bad — the client is waiting on that FIFO either way.
#[test]
fn drain_answers_a_malformed_block_on_its_reply_path() {
    let (_, replies) = drained_bytes(b"voise: typo\nreply: /tmp/r.fifo\n\n");
    assert_eq!(replies[0].0, Some(PathBuf::from("/tmp/r.fifo")));
}

/// A bad block must not take the server down with it — the next one still
/// gets served.
#[test]
fn drain_keeps_serving_after_a_malformed_block() {
    assert_eq!(
        drained("voise: typo\n\ntext: still here\n\n"),
        ["still here"]
    );
}

/// …and neither must a request that fails inside the model.
#[test]
fn drain_keeps_serving_after_a_failing_request() {
    let served = RefCell::new(0usize);
    let mut replies = Vec::new();
    let mut serve = |_request: WireRequest| -> Result<String, BoxErr> {
        *served.borrow_mut() += 1;
        Err("generation produced no frames before EOS".into())
    };
    let mut reply = |_to: Option<&Path>, line: &str| replies.push(line.to_string());
    drain(
        BufReader::new("text: one\n\ntext: two\n\n".as_bytes()),
        &mut serve,
        &mut reply,
    );
    assert_eq!(served.into_inner(), 2);
    assert!(replies.iter().all(|line| line.starts_with("err ")));
}

/// Two requests run together without a blank line look like one block
/// with repeated keys, and are refused rather than half-served.
#[test]
fn drain_refuses_interleaved_requests() {
    let (served, replies) =
        drained_bytes(b"text: from client a\ntext: from client b\ntokens: /x\n\n");
    assert!(served.is_empty());
    assert!(replies[0].1.contains("interleaved"), "{replies:?}");
}

/// An over-long line is refused without buffering it whole, and the drain
/// carries on with the next block.
#[test]
fn drain_refuses_an_over_long_line() {
    let mut input = b"text: ".to_vec();
    input.extend(std::iter::repeat_n(b'a', MAX_REQUEST_LINE_BYTES * 3));
    input.extend(b"\n\ntext: next\n\n");
    let (served, replies) = drained_bytes(&input);
    assert_eq!(served, ["next"]);
    assert!(replies[0].1.contains("longer than"), "{replies:?}");
}

#[test]
fn drain_refuses_an_over_long_line_at_eof() {
    let mut input = b"text: ".to_vec();
    input.extend(std::iter::repeat_n(b'a', MAX_REQUEST_LINE_BYTES + 10));
    let (served, replies) = drained_bytes(&input);
    assert!(served.is_empty());
    assert!(replies[0].1.contains("longer than"), "{replies:?}");
}

#[test]
fn drain_refuses_a_non_utf8_line() {
    let (served, replies) = drained_bytes(b"text: \xff\xfe\n\ntext: fine\n\n");
    assert_eq!(served, ["fine"]);
    assert!(replies[0].1.contains("UTF-8"), "{replies:?}");
}

/// A read error ends the drain without serving the half-read block.
#[test]
fn drain_stops_on_a_read_error() {
    struct Failing;
    impl std::io::Read for Failing {
        fn read(&mut self, _buf: &mut [u8]) -> std::io::Result<usize> {
            Err(std::io::Error::other("pipe broke"))
        }
    }
    let mut served = 0usize;
    let mut serve = |_request: WireRequest| -> Result<String, BoxErr> {
        served += 1;
        Ok(String::new())
    };
    let mut reply = |_to: Option<&Path>, _line: &str| {};
    drain(BufReader::new(Failing), &mut serve, &mut reply);
    assert_eq!(served, 0);
}

#[test]
fn frame_lines_are_flushed_token_rows() {
    let mut out = Vec::new();
    write_frame_line(&mut out, &[1, 22, 333]).expect("write");
    assert_eq!(out, b"1 22 333\n");
}
