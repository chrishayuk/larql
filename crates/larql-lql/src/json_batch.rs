//! `larql lql --json`: a batch as JSON lines, one per statement, so a harness reads numbers rather than tables.
//!
//! ```text
//! {"statement": "<text>", "ok": true,  "kind": "<kind>", "data": {...} | null, "lines": ["..."]}
//! {"statement": "<text>", "ok": false, "error": "<message>"}
//! ```
//!
//! The measuring statements (`INFER`, `COMPARE RESIDUAL`, `PREVIOUS TOKEN`, `LENS`) carry `data`, built from the
//! same values their text prints, at full precision. The statements that only change the session (`USE`, `LET`,
//! the `CAPTURE … AS` forms, `EXPORT` / `IMPORT CAPTURE`, `SHOW PROMPTS` / `SHOW CAPTURES`) carry `data: null`
//! and their text. Every other statement is refused: a statement that has no JSON form is never printed as text
//! for a reader expecting records.

use serde_json::{json, Value};

use crate::ast::Statement;
use crate::executor::Session;
use crate::parser;
use crate::repl::{statement_label, BatchOutcome};
use crate::statement_split::batch_statements;

/// A statement's JSON form: its record's `kind`, and whether it carries `data`.
fn json_form(stmt: &Statement) -> Option<(&'static str, bool)> {
    Some(match stmt {
        Statement::Infer { .. } => ("infer", true),
        Statement::CompareResidual { .. } => ("compare_residual", true),
        Statement::PreviousToken { .. } => ("previous_token", true),
        Statement::Lens { .. } => ("lens", true),
        Statement::Use { .. } => ("use", false),
        Statement::Let { .. } => ("let", false),
        Statement::CaptureRows { .. }
        | Statement::CaptureHeadOutput { .. }
        | Statement::CaptureResidual { .. }
        | Statement::CaptureSite { .. } => ("capture", false),
        Statement::ExportCapture { .. } => ("export_capture", false),
        Statement::ImportCapture { .. } => ("import_capture", false),
        Statement::ShowPrompts | Statement::ShowCaptures => ("show", false),
        _ => return None,
    })
}

fn failed(statement: &str, error: String) -> Value {
    json!({ "statement": statement, "ok": false, "error": error })
}

/// The record of a statement that ran: refused when its JSON form carries data and it reported none, which a
/// measuring statement only does on a backend that does not report — never printed as an empty success.
fn executed(
    text: &str,
    verb: &str,
    (kind, has_data): (&'static str, bool),
    data: Option<Value>,
    lines: Vec<String>,
) -> Value {
    if has_data && data.is_none() {
        return failed(text, format!("{verb} produced no record on this backend"));
    }
    json!({ "statement": text, "ok": true, "kind": kind, "data": data, "lines": lines })
}

/// Run `input` in `session`, one JSON line per statement. A batch writes nothing after a failure, as
/// [`crate::run_batch_outcome_in`]. The session reports only for the batch.
pub fn run_batch_json_in(session: &mut Session, input: &str) -> BatchOutcome {
    let mut outcome = BatchOutcome::default();
    session.set_reporting(true);
    for text in batch_statements(input) {
        let record = match parser::parse(&text) {
            Err(e) => failed(&text, e.to_string()),
            Ok(stmt) if outcome.errors > 0 && stmt.writes_artifact() => failed(
                &text,
                format!(
                    "refused `{}`: {} earlier statement(s) in this batch failed, and a batch writes \
                     nothing after a failure",
                    statement_label(&text),
                    outcome.errors
                ),
            ),
            Ok(stmt) => match json_form(&stmt) {
                None => failed(
                    &text,
                    format!("{} has no JSON form; run it without --json", stmt.verb()),
                ),
                Some((kind, has_data)) => match session.execute(&stmt) {
                    Err(e) => failed(&text, e.to_string()),
                    Ok(lines) => executed(&text, stmt.verb(), (kind, has_data), session.take_report(), lines),
                },
            },
        };
        if record["ok"] == json!(false) {
            outcome.errors += 1;
        }
        outcome.lines.push(record.to_string());
    }
    session.set_reporting(false);
    outcome.contract_violations = session.contract_violations();
    outcome
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_measuring_statement_that_reported_nothing_is_a_failed_record() {
        let r = executed(
            "INFER p;",
            "INFER",
            ("infer", true),
            None,
            vec!["text".into()],
        );
        assert_eq!(r["ok"], false);
        assert!(r["error"]
            .as_str()
            .unwrap()
            .contains("INFER produced no record"));
        let r = executed(
            "LET p = \"x\";",
            "LET",
            ("let", false),
            None,
            vec!["p".into()],
        );
        assert_eq!(
            (r["ok"].clone(), r["data"].clone()),
            (json!(true), Value::Null)
        );
    }
}
