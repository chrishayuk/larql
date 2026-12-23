//! The interactive REPL, run as a user runs it: a process reading lines from
//! its standard input. The process is this test binary again, asked for
//! [`repl_child`] alone, so the session under test is the real loop and its
//! history goes to a home directory of the test's own.

use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

/// Set in the child process only: [`repl_child`] runs the REPL when it is.
const CHILD: &str = "LARQL_LQL_TEST_REPL_CHILD";

/// The child's body, and nothing in an ordinary run of the tests.
#[test]
fn repl_child() {
    if std::env::var_os(CHILD).is_some() {
        larql_lql::run_repl();
    }
}

/// What the REPL printed, on stdout and on stderr, given `input` line by line.
fn repl(home: &Path, input: &str) -> (String, String) {
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "repl_child", "--nocapture"])
        .env(CHILD, "1")
        .env("HOME", home)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(input.as_bytes())
        .unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success(), "{output:?}");
    (
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

#[test]
fn a_session_runs_statements_until_exit() {
    let home = tempfile::tempdir().unwrap();
    let (out, err) = repl(
        home.path(),
        "\nSHOW\n  MODELS;\nSTATS;\nNOT A STATEMENT;\nhelp\nclear\nexit\nSTATS;\n",
    );
    assert!(out.contains("Lazarus Query Language"), "{out}");
    // Two lines made one statement.
    let models = larql_lql::repl::run_batch("SHOW MODELS;").unwrap();
    assert!(out.contains(&models[0]), "{out}");
    assert!(out.contains("REPL commands (no semicolon)"), "{out}");
    assert!(out.contains("\x1B[2J"), "{out:?}");
    assert!(out.contains("Goodbye."), "{out}");
    // One failure to execute and one to parse; neither ended the session, and
    // the statement after `exit` did not run.
    assert_eq!(err.matches("Error: ").count(), 2, "{err}");
}

#[test]
fn the_end_of_input_ends_the_session_and_history_outlives_it() {
    let home = tempfile::tempdir().unwrap();
    let history = home.path().join(".larql_history");
    let (out, _) = repl(home.path(), "SHOW MODELS;\n");
    assert!(out.contains("Goodbye."), "{out}");
    assert!(std::fs::read_to_string(&history)
        .unwrap()
        .contains("SHOW MODELS;"));
    // The next session keeps the lines of the last.
    repl(home.path(), "STATS;\n");
    let kept = std::fs::read_to_string(&history).unwrap();
    assert!(
        kept.contains("SHOW MODELS;") && kept.contains("STATS;"),
        "{kept}"
    );
}
