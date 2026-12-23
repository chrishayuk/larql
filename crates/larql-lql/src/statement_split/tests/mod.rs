use super::*;

// ── Statement splitting ──

#[test]
fn split_single_statement() {
    let stmts = split_statements("STATS;");
    assert_eq!(stmts.len(), 1);
    assert_eq!(stmts[0].trim(), "STATS;");
}

#[test]
fn split_multiple_statements() {
    let stmts = split_statements("STATS; SHOW MODELS;");
    assert_eq!(stmts.len(), 2);
}

#[test]
fn split_preserves_strings_with_semicolons() {
    let stmts = split_statements(r#"WALK "hello; world" TOP 5;"#);
    assert_eq!(stmts.len(), 1);
    assert!(stmts[0].contains("hello; world"));
}

#[test]
fn split_multiline() {
    let stmts = split_statements("STATS;\nSHOW MODELS;\nSHOW LAYERS;");
    assert_eq!(stmts.len(), 3);
}

#[test]
fn split_empty_input() {
    let stmts = split_statements("");
    assert!(stmts.is_empty());
}

#[test]
fn split_trailing_text_without_semicolon() {
    let stmts = split_statements("STATS; SHOW MODELS");
    assert_eq!(stmts.len(), 2);
}

// ── String / quote handling in split_statements ──────────────────

#[test]
fn split_preserves_single_quoted_strings() {
    let stmts = split_statements(r#"WALK 'hello; world' TOP 5;"#);
    assert_eq!(stmts.len(), 1);
    assert!(stmts[0].contains("hello; world"));
}

#[test]
fn split_handles_double_then_single_quotes() {
    let stmts = split_statements(r#"A "x;" B 'y;' C;"#);
    assert_eq!(stmts.len(), 1);
}

#[test]
fn split_two_statements_each_with_quoted_semicolon() {
    let stmts = split_statements(r#"A "x;y"; B 'p;q';"#);
    assert_eq!(stmts.len(), 2);
}

// ── Comments ──

#[test]
fn a_statement_inside_a_comment_never_runs() {
    let text = "-- DELETE FROM EDGES WHERE layer = 3 AND feature = 1; COMPACT MINOR;\nSTATS;";
    assert_eq!(batch_statements(text), ["STATS;"]);
}

#[test]
fn a_comment_after_a_statement_hides_the_rest_of_its_line_only() {
    let text = "STATS; -- COMPACT MINOR;\nSHOW MODELS;";
    assert_eq!(batch_statements(text), ["STATS;", "SHOW MODELS;"]);
}

#[test]
fn an_apostrophe_in_a_comment_opens_no_string() {
    let text = "-- don't\nSTATS; -- it's fine\nSHOW MODELS;";
    assert_eq!(batch_statements(text), ["STATS;", "SHOW MODELS;"]);
}

#[test]
fn two_dashes_inside_a_string_are_text() {
    let text = r#"WALK "a -- b; \" -- c" TOP 5; STATS;"#;
    assert_eq!(
        batch_statements(text),
        [r#"WALK "a -- b; \" -- c" TOP 5;"#, "STATS;"]
    );
}
