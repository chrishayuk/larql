//! What the attention statements refuse, and with what reason.

use larql_lql::Session;

use crate::support::*;

#[test]
fn without_a_vindex3_binding_they_are_refused() {
    let mut none = Session::new();
    for stmt in [
        "ATTENTION TOKENS (1) HEAD L0H0;",
        "INDUCTION TOKENS (1, 2, 1, 2);",
        "CAPTURE VALUES FROM TOKENS (1) AT POSITION 0 HEAD L0H0 AS v;",
        "INFER \"x\" WITH VALUES v;",
        "INFER TOKENS (1, 2);",
    ] {
        assert!(
            refused(&mut none, stmt).contains("No backend loaded"),
            "{stmt}"
        );
    }
    let dir = tempfile::tempdir().unwrap();
    larql_inference::test_utils::write_synthetic_model_dir(dir.path()).unwrap();
    let mut dense = Session::new();
    run(&mut dense, &format!("USE \"{}\";", q(dir.path())));
    for stmt in [
        "ATTENTION TOKENS (1) HEAD L0H0;",
        "INFER \"x\" PROBE (\"x\");",
    ] {
        let err = refused(&mut dense, stmt);
        assert!(
            err.contains("this session is not bound to one"),
            "{stmt}: {err}"
        );
    }
}

#[test]
fn heads_positions_and_prompts_outside_the_program_are_refused() {
    let fixture = Fixture::tokenless();
    let mut s = fixture.session();
    for (stmt, says) in [
        (
            "ATTENTION TOKENS (1, 2) HEAD L2H0;",
            "L2H0: the program has 2 layers (0-1)",
        ),
        (
            "ATTENTION TOKENS (1, 2) HEAD L0H0 AT POSITION 2;",
            "position 2 is outside the prompt (positions 0-1)",
        ),
        (
            "CAPTURE KEYS FROM TOKENS (1, 2) AT POSITION 5 HEAD L0H0 AS k;",
            "position 5 is outside the prompt",
        ),
        (
            "ATTENTION TOKENS (1, 999) HEAD L0H0;",
            "token id 999 is outside the vocabulary (0-127)",
        ),
        (
            "ATTENTION \"text\" HEAD L0H0;",
            "a text prompt needs a tokenizer",
        ),
        (
            "INFER TOKENS (1, 2) PROBE (\"x\");",
            "PROBE needs a tokenizer",
        ),
        (
            "INDUCTION TOKENS (1, 2, 3, 4);",
            "does not end in a block of at least 2 tokens written twice",
        ),
        (
            "INFER TOKENS (1, 2) WITH VALUES missing;",
            "no capture named `missing`",
        ),
    ] {
        let err = refused(&mut s, stmt);
        assert!(err.contains(says), "{stmt}: {err}");
    }
}

#[test]
fn an_edit_must_name_rows_the_capture_holds() {
    let fixture = Fixture::new();
    let mut s = fixture.session();
    run(&mut s, &format!("LET p = \"{PROMPT}\";"));
    run(
        &mut s,
        "CAPTURE VALUES FROM p AT POSITIONS (1, 2) HEAD L0H0 AS two;",
    );
    for (stmt, says) in [
        ("INFER p WITH KEYS two;", "the capture holds no key rows"),
        (
            "INFER p WITH VALUES two HEAD L0H1;",
            "the capture holds no value rows at those heads",
        ),
        (
            "INFER p WITH VALUES two AT POSITION 3;",
            "holds L0H0 at more than one position",
        ),
        (
            "INFER p WITH VALUES two HEAD L0H5;",
            "L0H5: layer 0 has 2 KV heads",
        ),
        (
            "INFER p WITH VALUES two AT POSITION 9;",
            "position 9 is outside the prompt",
        ),
        ("INFER p PROBE (\"The capital\");", "encodes to 2 tokens"),
        ("INFER p WATCH L9H0;", "L9H0: the program has 2 layers"),
    ] {
        let err = refused(&mut s, stmt);
        assert!(err.contains(says), "{stmt}: {err}");
    }
    // Rows at two positions go back where each was taken.
    let lines = run(&mut s, "INFER p TOP 1 WITH VALUES two;");
    assert_eq!(lines[0], "with values two: L0H0@1 L0H0@2");
}

#[test]
fn the_public_profile_refuses_them() {
    use larql_lql::CapabilityProfile;
    let mut s = Session::new();
    s.set_profile(CapabilityProfile::PublicExplorer);
    for stmt in [
        "LET p = \"x\";",
        "SHOW CAPTURES;",
        "INDUCTION TOKENS (1, 1);",
        "EXPORT CAPTURE v TO \"v.json\";",
        // The instrument's INFER forms read per-head attention or change the forward pass (D1).
        "INFER \"x\" PROBE (\" y\");",
        "INFER \"x\" WATCH L0H0;",
        "INFER \"x\" PROBE TOKENS (1);",
        "INFER \"x\" SCORE;",
        "INFER \"x\" WITH VALUES v;",
        "INFER \"x\" WITH ZERO HEAD L0H0;",
        "INFER TOKENS (1, 2);",
    ] {
        assert!(refused(&mut s, stmt).contains("PUBLIC_EXPLORER"), "{stmt}");
    }
}
