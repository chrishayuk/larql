//! The token-row file format: one audio frame per line, `rvq`
//! whitespace-separated codec ids, `#` comments and blank lines ignored —
//! the format `moss_codec_cli.py` reads and writes.
//!
//! It is the hand-off between generation and the external codec
//! (`docs/tts-funnel.md` §6), and the format of a voice reference. Both
//! `larql run --speak` and `larql speak-serve` read and write it through
//! this module, so the two paths cannot drift.

use std::io::Read;
use std::num::ParseIntError;
use std::path::{Path, PathBuf};

use ndarray::Array2;

/// The comment line heading every generated token file.
pub const TOKEN_ROWS_HEADER: &str = "# larql run --speak: generated MOSS audio tokens";

/// Upper bound on a voice reference read on behalf of a request. A real
/// reference is a few hundred frames of 16 ids (tens of KiB); 8 MiB is
/// two orders of magnitude of headroom while still refusing to pull an
/// arbitrary large file into memory because a request named it.
pub const MAX_VOICE_REFERENCE_BYTES: u64 = 8 * 1024 * 1024;

/// Why a token-row file could not be read.
#[derive(Debug, thiserror::Error)]
pub enum TokenRowsError {
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Parse(#[from] ParseIntError),
    #[error("{}: expected {expected} ids per row, found {found}", path.display())]
    RowWidth {
        path: PathBuf,
        expected: usize,
        found: usize,
    },
    #[error("{}: no token rows", path.display())]
    Empty { path: PathBuf },
    #[error("{}: not a regular file", path.display())]
    NotARegularFile { path: PathBuf },
    #[error("{}: larger than the {limit}-byte limit for a token-row file", path.display())]
    TooLarge { path: PathBuf, limit: u64 },
    #[error("{}: not valid UTF-8", path.display())]
    NotUtf8 { path: PathBuf },
}

/// Parse token rows out of `text`. `path` only labels errors.
pub fn parse_token_rows(
    text: &str,
    rvq: usize,
    path: &Path,
) -> Result<Array2<u32>, TokenRowsError> {
    let mut rows: Vec<u32> = Vec::new();
    let mut count = 0usize;
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let values: Vec<u32> = line
            .split_whitespace()
            .map(str::parse)
            .collect::<Result<_, _>>()?;
        if values.len() != rvq {
            return Err(TokenRowsError::RowWidth {
                path: path.to_path_buf(),
                expected: rvq,
                found: values.len(),
            });
        }
        rows.extend(values);
        count += 1;
    }
    if count == 0 {
        return Err(TokenRowsError::Empty {
            path: path.to_path_buf(),
        });
    }
    Array2::from_shape_vec((count, rvq), rows).map_err(|error| {
        // Unreachable by construction (every row was checked to be `rvq`
        // wide), but reported rather than unwrapped.
        TokenRowsError::Io(std::io::Error::other(error.to_string()))
    })
}

/// Read a token-row file from any path the operator names — a regular
/// file, a FIFO, a process substitution. This is `run --speak --voice`'s
/// reader, where the path comes from the person running the command.
pub fn read_token_rows(path: &Path, rvq: usize) -> Result<Array2<u32>, TokenRowsError> {
    parse_token_rows(&std::fs::read_to_string(path)?, rvq, path)
}

/// Read a token-row file named by a *request* rather than by the
/// operator: it must be a regular file (never a FIFO or device that could
/// block or stream forever) and at most `limit` bytes.
pub fn read_token_rows_bounded(
    path: &Path,
    rvq: usize,
    limit: u64,
) -> Result<Array2<u32>, TokenRowsError> {
    let file = std::fs::File::open(path)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Err(TokenRowsError::NotARegularFile {
            path: path.to_path_buf(),
        });
    }
    if metadata.len() > limit {
        return Err(too_large(path, limit));
    }
    // The size check above can race a writer; `take` makes the bound hold
    // regardless of what the file grows to after the check.
    let mut bytes = Vec::new();
    file.take(limit.saturating_add(1)).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > limit {
        return Err(too_large(path, limit));
    }
    let text = String::from_utf8(bytes).map_err(|_| TokenRowsError::NotUtf8 {
        path: path.to_path_buf(),
    })?;
    parse_token_rows(&text, rvq, path)
}

fn too_large(path: &Path, limit: u64) -> TokenRowsError {
    TokenRowsError::TooLarge {
        path: path.to_path_buf(),
        limit,
    }
}

/// One frame as a token-row line, without the newline.
pub fn format_frame_line(codes: &[u32]) -> String {
    let row: Vec<String> = codes.iter().map(u32::to_string).collect();
    row.join(" ")
}

/// A whole token file: the header comment, then one line per frame.
pub fn format_token_rows(frames: &[Vec<u32>]) -> String {
    let width = frames.first().map_or(0, Vec::len);
    let mut out = String::with_capacity(frames.len() * width * 5 + TOKEN_ROWS_HEADER.len() + 1);
    out.push_str(TOKEN_ROWS_HEADER);
    out.push('\n');
    for frame in frames {
        out.push_str(&format_frame_line(frame));
        out.push('\n');
    }
    out
}

/// Write a token file, creating its parent directory if needed.
pub fn write_token_rows(path: &Path, frames: &[Vec<u32>]) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, format_token_rows(frames))
}
