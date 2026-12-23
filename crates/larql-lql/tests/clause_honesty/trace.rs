//! `TRACE`: what its clauses report, and what it refuses.

use crate::support::*;

#[test]
fn trace_says_which_token_of_a_longer_answer_it_tracks() {
    let dir = v2_vindex();
    split_at_spaces(dir.path());
    let mut session = bound(dir.path());
    let one = run(&mut session, r#"TRACE "[1]" FOR "[3]";"#);
    assert!(!one.contains("tracking"), "{one}");
    let two = run(&mut session, r#"TRACE "[1]" FOR "[3] [4]";"#);
    assert!(
        two.contains(r#"tracking "[3]", the first of the answer's 2 tokens"#),
        "{two}"
    );
    // The rows are the ones for that token.
    let rows = |out: &str| -> Vec<String> {
        out.lines()
            .skip_while(|line| !line.contains("Rank"))
            .map(String::from)
            .collect()
    };
    assert!(rows(&one).len() > 2, "{one}");
    assert_eq!(rows(&one), rows(&two));
}

#[test]
fn trace_refuses_an_answer_of_no_tokens() {
    let dir = v2_vindex();
    let err = refused(&mut bound(dir.path()), r#"TRACE "[1]" FOR "";"#);
    assert!(err.contains("encodes to no tokens"), "{err}");
}

#[test]
fn every_kind_of_trace_reports_a_pending_override() {
    let dir = v2_vindex();
    let mut session = bound(dir.path());
    let prompt = insert_knn(&mut session, ["[1]", "capital", "[7]"]);
    for clause in ["", "DECOMPOSE", r#"FOR "[3]""#] {
        let out = run(&mut session, &format!(r#"TRACE "{prompt}" {clause};"#));
        let (_, pending) = out
            .split_once("Pending retrieval override:\n")
            .unwrap_or_else(|| panic!("{clause}: {out}"));
        assert!(pending.trim_start().starts_with("[7] ("), "{out}");
        assert!(pending.contains("applied after logits"), "{out}");
    }
    let other = run(&mut session, r#"TRACE "[2]";"#);
    assert!(!other.contains("Pending retrieval override"), "{other}");
}

#[test]
fn layers_limits_every_kind_of_trace() {
    let dir = v2_vindex();
    let mut session = bound(dir.path());
    for clause in ["", "DECOMPOSE", r#"FOR "[3]""#] {
        let layers = |out: String| -> Vec<String> {
            out.lines()
                .filter_map(|line| line.split_whitespace().next())
                .filter(|word| ["emb", "L0", "L1"].contains(word))
                .map(String::from)
                .collect()
        };
        let all = layers(run(&mut session, &format!(r#"TRACE "[1]" {clause};"#)));
        assert_eq!(all, ["emb", "L0", "L1"], "{clause}");
        let one = layers(run(
            &mut session,
            &format!(r#"TRACE "[1]" {clause} LAYERS 1-1;"#),
        ));
        assert_eq!(one, ["L1"], "{clause}");
    }
}

#[test]
fn save_needs_every_position_and_then_writes_the_file() {
    let dir = v2_vindex();
    split_at_spaces(dir.path());
    let mut session = bound(dir.path());
    let out = tempfile::tempdir().unwrap();
    let file = out.path().join("t.trace");
    let err = refused(
        &mut session,
        &format!(r#"TRACE "[1] [2]" SAVE "{}";"#, lql_path(&file)),
    );
    assert!(err.contains("requires POSITIONS ALL"), "{err}");
    assert!(!file.exists());
    let saved = run(
        &mut session,
        &format!(
            r#"TRACE "[1] [2]" POSITIONS ALL SAVE "{}";"#,
            lql_path(&file)
        ),
    );
    assert!(saved.contains("Saved 2 token chains"), "{saved}");
    assert!(std::fs::metadata(&file).unwrap().len() > 0);
}

#[test]
fn a_binding_that_cannot_trace_refuses_and_says_why() {
    let dir = v2_vindex();
    declare_no_weights(dir.path());
    let err = refused(&mut bound(dir.path()), r#"TRACE "[1]";"#);
    assert!(err.contains("TRACE requires model weights"), "{err}");

    let quantised = q4k_vindex();
    let err = refused(&mut bound(quantised.path()), r#"TRACE "[1]";"#);
    assert!(err.contains("quantised (q4k)"), "{err}");

    let container = v3_container();
    let mut session = bound(container.path());
    let err = refused(&mut session, r#"TRACE "[3]" DECOMPOSE;"#);
    assert!(err.contains("TRACE with options"), "{err}");
    run(&mut session, r#"TRACE "[3]";"#);
}

#[test]
fn live_weights_trace_the_dense_model() {
    let (mut session, _checkpoint) = weight_session();
    let out = run(&mut session, r#"TRACE "[3]" DECOMPOSE;"#);
    assert!(out.contains("attn%"), "{out}");
}
