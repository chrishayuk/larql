use std::path::Path;

use crate::speech::token_rows::{
    format_frame_line, format_token_rows, parse_token_rows, read_token_rows,
    read_token_rows_bounded, write_token_rows, TokenRowsError, TOKEN_ROWS_HEADER,
};

const RVQ: usize = 3;

fn label() -> &'static Path {
    Path::new("voice.tokens")
}

#[test]
fn parse_skips_comments_and_blank_lines() {
    let rows = parse_token_rows("# header\n\n1 2 3\n  4 5 6  \n", RVQ, label()).expect("rows");
    assert_eq!(rows.shape(), &[2, RVQ]);
    assert_eq!(rows[[1, 2]], 6);
}

#[test]
fn parse_refuses_a_row_of_the_wrong_width() {
    let error = parse_token_rows("1 2\n", RVQ, label()).expect_err("width");
    assert!(matches!(
        error,
        TokenRowsError::RowWidth {
            expected: RVQ,
            found: 2,
            ..
        }
    ));
    assert_eq!(
        error.to_string(),
        "voice.tokens: expected 3 ids per row, found 2"
    );
}

#[test]
fn parse_refuses_a_file_with_no_rows() {
    let error = parse_token_rows("# only a comment\n", RVQ, label()).expect_err("empty");
    assert_eq!(error.to_string(), "voice.tokens: no token rows");
}

#[test]
fn parse_refuses_a_non_numeric_id() {
    let error = parse_token_rows("1 two 3\n", RVQ, label()).expect_err("parse");
    assert!(matches!(error, TokenRowsError::Parse(_)));
}

#[test]
fn format_round_trips_through_parse() {
    let frames = vec![vec![1, 2, 3], vec![40, 50, 60]];
    let text = format_token_rows(&frames);
    assert!(text.starts_with(TOKEN_ROWS_HEADER));
    let rows = parse_token_rows(&text, RVQ, label()).expect("round trip");
    assert_eq!(rows.row(1).to_vec(), vec![40, 50, 60]);
    assert_eq!(format_frame_line(&[7, 8, 9]), "7 8 9");
}

/// No frames is a header-only file, not a panic.
#[test]
fn format_handles_no_frames() {
    assert_eq!(format_token_rows(&[]), format!("{TOKEN_ROWS_HEADER}\n"));
}

#[test]
fn write_creates_the_parent_and_reads_back() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("nested/out.tokens.txt");
    write_token_rows(&path, &[vec![1, 2, 3]]).expect("write");
    let rows = read_token_rows(&path, RVQ).expect("read");
    assert_eq!(rows.shape(), &[1, RVQ]);
}

#[test]
fn bounded_read_accepts_a_small_regular_file() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("voice.tokens");
    std::fs::write(&path, "1 2 3\n").expect("write");
    let rows = read_token_rows_bounded(&path, RVQ, 1024).expect("read");
    assert_eq!(rows.shape(), &[1, RVQ]);
}

#[test]
fn bounded_read_refuses_a_file_over_the_limit() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("voice.tokens");
    std::fs::write(&path, "1 2 3\n4 5 6\n").expect("write");
    let error = read_token_rows_bounded(&path, RVQ, 4).expect_err("too large");
    assert!(matches!(error, TokenRowsError::TooLarge { limit: 4, .. }));
}

#[test]
fn bounded_read_refuses_a_directory() {
    let dir = tempfile::tempdir().expect("tempdir");
    let error = read_token_rows_bounded(dir.path(), RVQ, 1024).expect_err("directory");
    assert!(matches!(error, TokenRowsError::NotARegularFile { .. }));
}

#[test]
fn bounded_read_refuses_invalid_utf8() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("voice.tokens");
    std::fs::write(&path, [0xff, 0xfe, b'\n']).expect("write");
    let error = read_token_rows_bounded(&path, RVQ, 1024).expect_err("utf8");
    assert!(matches!(error, TokenRowsError::NotUtf8 { .. }));
}

#[test]
fn bounded_read_reports_a_missing_file() {
    let dir = tempfile::tempdir().expect("tempdir");
    let error =
        read_token_rows_bounded(&dir.path().join("absent"), RVQ, 1024).expect_err("missing");
    assert!(matches!(error, TokenRowsError::Io(_)));
}
