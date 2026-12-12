//! A small BF16 container (2 layers, 8 query heads over 2 KV heads) with a word-level tokenizer, a session over
//! it, and the engine's own capture for comparison.

use std::path::{Path, PathBuf};

use larql_lql::{parse, Session};
use larql_vindex::format::vindex3::fixtures::{bf16_container_with_q8_pack, DENSE_VOCAB};

/// The words the tokenizer knows besides `[i]`, and the id the first one takes.
const WORDS: [&str; 8] = [
    "The", "capital", "of", "France", "is", "Paris", "red", "blue",
];
const FIRST_WORD_ID: usize = 10;
pub const PROMPT: &str = "The capital of France is";
/// The same prompt with one word changed, the donor of a transplant.
pub const DONOR: &str = "The capital of red is";
pub const LAYERS: usize = 2;
pub const Q_HEADS: usize = 8;
pub const KV_HEADS: usize = 2;
pub const HEAD_DIM: usize = 8;
/// The residual width: the query heads side by side.
pub const HIDDEN: usize = Q_HEADS * HEAD_DIM;

fn token(i: usize) -> String {
    match i.checked_sub(FIRST_WORD_ID) {
        Some(w) if w < WORDS.len() => WORDS[w].to_string(),
        _ => format!("[{i}]"),
    }
}

/// Whitespace-split word-level vocabulary: each word one token.
fn tokenizer_json() -> String {
    let entries: serde_json::Map<String, serde_json::Value> =
        (0..DENSE_VOCAB).map(|i| (token(i), i.into())).collect();
    serde_json::json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
        "normalizer": null, "pre_tokenizer": {"type": "WhitespaceSplit"}, "post_processor": null,
        "decoder": null,
        "model": {"type": "WordLevel", "vocab": entries, "unk_token": "[0]"}
    })
    .to_string()
}

pub struct Fixture {
    pub dir: tempfile::TempDir,
    pub container: PathBuf,
}

impl Fixture {
    pub fn new() -> Self {
        let fixture = Self::tokenless();
        std::fs::write(fixture.container.join("tokenizer.json"), tokenizer_json()).unwrap();
        fixture
    }

    pub fn tokenless() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let container = bf16_container_with_q8_pack(dir.path());
        Self { dir, container }
    }

    pub fn path(&self, name: &str) -> PathBuf {
        self.dir.path().join(name)
    }

    pub fn session(&self) -> Session {
        let mut s = Session::new();
        run(&mut s, &format!("USE \"{}\";", q(&self.container)));
        s
    }
}

pub fn q(path: impl AsRef<Path>) -> String {
    path.as_ref().display().to_string().replace('\\', "\\\\")
}

pub fn run(s: &mut Session, stmt: &str) -> Vec<String> {
    try_run(s, stmt).unwrap_or_else(|e| panic!("{stmt}: {e}"))
}

pub fn try_run(s: &mut Session, stmt: &str) -> Result<Vec<String>, String> {
    let parsed = parse(stmt).map_err(|e| format!("parse: {e}"))?;
    s.execute(&parsed).map_err(|e| e.to_string())
}

/// The error `stmt` must fail with.
pub fn refused(s: &mut Session, stmt: &str) -> String {
    match try_run(s, stmt) {
        Ok(lines) => panic!("{stmt} ran: {lines:?}"),
        Err(e) => e,
    }
}

pub fn has(lines: &[String], needle: &str) -> bool {
    lines.iter().any(|l| l.contains(needle))
}

/// The weights an `ATTENTION` table prints, by source position.
pub fn table(lines: &[String]) -> Vec<(usize, f64)> {
    lines
        .iter()
        .filter_map(|l| {
            let mut words = l.split_whitespace();
            let source = words.next()?.parse().ok()?;
            let weight = words.last()?.parse().ok()?;
            Some((source, weight))
        })
        .collect()
}

/// The probability a `PROBE` line prints for `token`.
pub fn probe(lines: &[String], token: &str) -> f64 {
    let key = format!("p({token:?}) ");
    let line = lines
        .iter()
        .find(|l| l.contains(&key))
        .unwrap_or_else(|| panic!("no {key} in {lines:?}"));
    let rest = &line[line.find(&key).unwrap() + key.len()..];
    rest.split_whitespace().next().unwrap().parse().unwrap()
}

/// The line a `WATCH` prints.
pub fn watch_line(lines: &[String]) -> String {
    lines
        .iter()
        .find(|l| l.contains(" from "))
        .cloned()
        .unwrap_or_else(|| panic!("no WATCH line in {lines:?}"))
}
