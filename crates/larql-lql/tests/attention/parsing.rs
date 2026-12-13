//! Every form parses into the statement it names, and every wrong word says what would have been accepted.

use larql_lql::ast::{HeadRef, InferAnalysis, Prompt, PromptSource, RowEdit, RowKind, Watch};
use larql_lql::{parse, Statement};

fn parsed(source: &str) -> Statement {
    parse(source).unwrap_or_else(|e| panic!("{source}: {e}"))
}

fn error(source: &str) -> String {
    match parse(source) {
        Ok(statement) => panic!("{source} parsed as {statement:?}"),
        Err(e) => e.to_string(),
    }
}

fn head(layer: usize, head: usize) -> HeadRef {
    HeadRef { layer, head }
}

#[test]
fn let_binds_text_ids_or_a_file() {
    for (source, expected) in [
        ("LET p = \"a b\";", PromptSource::Text("a b".into())),
        (
            "let p = tokens (1, 2,3);",
            PromptSource::Tokens(vec![1, 2, 3]),
        ),
        (
            "LET p = TOKENS FROM \"ids.txt\";",
            PromptSource::TokensFile("ids.txt".into()),
        ),
    ] {
        match parsed(source) {
            Statement::Let { name, source } => {
                assert_eq!(name, "p");
                assert_eq!(source, expected);
            }
            other => panic!("{other:?}"),
        }
    }
}

#[test]
fn a_prompt_is_text_ids_or_a_name_wherever_one_is_taken() {
    match parsed("INFER snake TOP 3;") {
        Statement::Infer {
            prompt, analysis, ..
        } => {
            assert_eq!(prompt, Prompt::Named("snake".into()));
            assert!(analysis.is_empty());
        }
        other => panic!("{other:?}"),
    }
    match parsed("INDUCTION TOKENS (1, 2, 1, 2) TOP 4;") {
        Statement::Induction { prompt, top } => {
            assert_eq!(prompt, Prompt::Tokens(vec![1, 2, 1, 2]));
            assert_eq!(top, Some(4));
        }
        other => panic!("{other:?}"),
    }
    match parsed("INDUCTION repeat;") {
        Statement::Induction { prompt, top } => {
            assert_eq!(prompt, Prompt::Named("repeat".into()));
            assert_eq!(top, None);
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(Prompt::from("x").text(), Some("x"));
    assert_eq!(Prompt::Named("x".into()).text(), None);
}

#[test]
fn attention_takes_heads_a_position_a_top_and_edits_in_any_order() {
    match parsed(
        "ATTENTION snake HEADS (L5H5, l6h9) TOP 3 AT POSITION 12 WITH KEYS k, VALUES v HEAD L1H2 AT POSITIONS (4, 5);",
    ) {
        Statement::Attention {
            prompt,
            heads,
            position,
            top,
            edits,
        } => {
            assert_eq!(prompt, Prompt::Named("snake".into()));
            assert_eq!(heads, vec![head(5, 5), head(6, 9)]);
            assert_eq!(position, Some(12));
            assert_eq!(top, Some(3));
            assert_eq!(
                edits,
                vec![
                    RowEdit {
                        kind: RowKind::Keys,
                        capture: "k".into(),
                        heads: vec![],
                        positions: vec![],
                    }
                    .into(),
                    RowEdit {
                        kind: RowKind::Values,
                        capture: "v".into(),
                        heads: vec![head(1, 2)],
                        positions: vec![4, 5],
                    }
                    .into(),
                ]
            );
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn infer_takes_probes_a_watch_and_edits_beside_its_clauses() {
    match parsed(
        "INFER snake PROBE (\" snake\", \" red\") WATCH L5H5 TOP 4 GENERATE 3 WITH VALUES red AT POSITION 5;",
    ) {
        Statement::Infer {
            top,
            generate,
            analysis,
            ..
        } => {
            assert_eq!(top, None, "TOP after WATCH is the watch's");
            assert_eq!(generate, Some(3));
            assert_eq!(
                analysis,
                InferAnalysis {
                    probes: vec![" snake".into(), " red".into()],
                    probe_ids: vec![],
                    watch: Some(Watch {
                        heads: vec![head(5, 5)],
                        top: Some(4),
                        source: None,
                    }),
                    edits: vec![RowEdit {
                        kind: RowKind::Values,
                        capture: "red".into(),
                        heads: vec![],
                        positions: vec![5],
                    }
                    .into()],
                    score: None,
                }
            );
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn capture_rows_export_import_and_show_parse() {
    match parsed("CAPTURE VALUES FROM red AT POSITION 5 HEADS (L5H5, L5H1) AS red_values;") {
        Statement::CaptureRows {
            kind,
            prompt,
            positions,
            heads,
            name,
        } => {
            assert_eq!(kind, RowKind::Values);
            assert_eq!(prompt, Prompt::Named("red".into()));
            assert_eq!(positions, vec![5]);
            assert_eq!(heads, vec![head(5, 5), head(5, 1)]);
            assert_eq!(name, "red_values");
        }
        other => panic!("{other:?}"),
    }
    let keys = parsed("CAPTURE KEYS FROM \"a b\" HEAD L0H1 AT POSITIONS (0, 1) AS k;");
    assert_eq!(keys.verb(), "CAPTURE KEYS");
    assert!(matches!(
        parsed("EXPORT CAPTURE k TO \"k.json\";"),
        Statement::ExportCapture { ref name, ref output } if name == "k" && output == "k.json"
    ));
    assert!(matches!(
        parsed("IMPORT CAPTURE k FROM \"k.json\";"),
        Statement::ImportCapture { ref name, ref input } if name == "k" && input == "k.json"
    ));
    assert!(matches!(parsed("SHOW PROMPTS;"), Statement::ShowPrompts));
    assert!(matches!(parsed("SHOW CAPTURES;"), Statement::ShowCaptures));
    // The existing forms still parse as before.
    assert!(matches!(
        parsed("CAPTURE logits FOR \"x\" TO \"l.npy\";"),
        Statement::Capture { .. }
    ));
    assert!(matches!(
        parsed("EXPORT WEIGHT \"t\" TO \"t.npy\";"),
        Statement::ExportWeight { .. }
    ));
}

#[test]
fn heads_read_as_layer_and_head_and_print_back() {
    assert_eq!(HeadRef::parse("L12H0"), Some(head(12, 0)));
    assert_eq!(HeadRef::parse("l1h2"), Some(head(1, 2)));
    for word in ["L", "LH", "L1", "L1H", "LxH1", "H1L1", "L1H1x"] {
        assert_eq!(HeadRef::parse(word), None, "{word}");
    }
    assert_eq!(head(7, 10).to_string(), "L7H10");
}

#[test]
fn a_wrong_word_says_what_would_have_been_accepted() {
    for (source, says) in [
        (
            "ATTENTION snake;",
            "after ATTENTION <prompt> expected HEAD or HEADS",
        ),
        ("ATTENTION snake HEAD 5;", "expected a head such as L5H5"),
        (
            "ATTENTION snake HEAD L1H1 AT 3;",
            "after AT expected POSITION or POSITIONS",
        ),
        (
            "ATTENTION snake HEAD L1H1 AT POSITIONS (1, 2);",
            "ATTENTION reads one position",
        ),
        (
            "ATTENTION 5 HEAD L1H1;",
            "after ATTENTION expected \"<text>\"",
        ),
        ("ATTENTION L1H1 HEAD L1H1;", "a prompt name"),
        ("LET = \"x\";", "after LET expected a name"),
        ("LET head = \"x\";", "after LET expected a name"),
        ("LET p \"x\";", "after LET p expected ="),
        ("LET p = 5;", "after = expected \"<text>\" or TOKENS"),
        (
            "LET p = TOKENS \"f\";",
            "after TOKENS expected (<id>, ...) or FROM",
        ),
        (
            "CAPTURE VALUES red AT POSITION 1 HEAD L0H0 AS v;",
            "after CAPTURE VALUES expected FROM",
        ),
        (
            "CAPTURE KEYS FROM red HEAD L0H0 AS v;",
            "expected AT POSITION, HEAD or HEADS",
        ),
        (
            "CAPTURE KEYS FROM red AT POSITION 1 HEAD L0H0 v;",
            "expected AS",
        ),
        (
            "CAPTURE nothing FOR \"x\" TO \"a.npy\";",
            "VALUES, KEYS, HEAD OUTPUT, RESIDUAL FROM, or SITE",
        ),
        (
            "INFER snake WITH SITES v;",
            "after WITH expected VALUES, KEYS, OUTPUT, ZERO, RESIDUAL, SITE or EDGE",
        ),
        ("INFER snake WITH VALUES;", "after VALUES expected a name"),
        ("INFER snake WATCH snake;", "expected a head such as L5H5"),
        (
            "EXPORT CAPTURE k \"k.json\";",
            "after EXPORT CAPTURE k expected TO",
        ),
        (
            "IMPORT CAPTURE k \"k.json\";",
            "after IMPORT CAPTURE k expected FROM",
        ),
        ("IMPORT k FROM \"k.json\";", "after IMPORT expected CAPTURE"),
    ] {
        let message = error(source);
        assert!(message.contains(says), "{source}: {message}");
    }
}
