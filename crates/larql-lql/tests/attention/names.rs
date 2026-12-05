//! `LET`, `SHOW PROMPTS`, `SHOW CAPTURES`, `EXPORT CAPTURE` and `IMPORT CAPTURE`: what a session holds by
//! name, and the file the CLI reads.

use larql_lql::Session;
use larql_vindex::format::vindex3::opplan::exec::intervene_rows_file::CacheRowCaptureFile;

use crate::support::*;

#[test]
fn let_names_text_and_ids_and_show_prompts_lists_them() {
    let mut s = Session::new();
    assert!(has(&run(&mut s, "SHOW PROMPTS;"), "No prompts"));
    assert_eq!(
        run(&mut s, "LET france = \"The capital of France is\";"),
        ["france = \"The capital of France is\""]
    );
    assert_eq!(
        run(&mut s, "LET ids = TOKENS (1, 2, 3);"),
        ["ids = TOKENS (1, 2, 3)  3 tokens"]
    );
    let long: Vec<String> = (0..20).map(|i| i.to_string()).collect();
    run(&mut s, &format!("LET long = TOKENS ({});", long.join(", ")));
    let text = "x".repeat(100);
    run(&mut s, &format!("LET wide = \"{text}\";"));
    assert_eq!(
        run(&mut s, "LET ids = TOKENS (4);"),
        ["ids = TOKENS (4)  1 tokens (replaced)"]
    );
    let shown = run(&mut s, "SHOW PROMPTS;");
    assert_eq!(shown.len(), 4, "{shown:?}");
    assert!(
        has(&shown, "france  \"The capital of France is\""),
        "{shown:?}"
    );
    assert!(
        has(&shown, "TOKENS (0, 1, 2, 3, 4, 5, 6, 7, ...)  20 tokens"),
        "{shown:?}"
    );
    assert!(has(&shown, "\"..."), "{shown:?}");
}

#[test]
fn let_reads_ids_from_a_file_once_and_refuses_a_file_that_holds_none() {
    let dir = tempfile::tempdir().unwrap();
    let ids = dir.path().join("ids.tokens");
    std::fs::write(&ids, "50256,1\n2 3\t4,\n").unwrap();
    let mut s = Session::new();
    let line = run(&mut s, &format!("LET r = TOKENS FROM \"{}\";", q(&ids)));
    assert_eq!(line, ["r = TOKENS (50256, 1, 2, 3, 4)  5 tokens"]);

    let empty = dir.path().join("empty.tokens");
    std::fs::write(&empty, " ,\n").unwrap();
    assert!(
        refused(&mut s, &format!("LET e = TOKENS FROM \"{}\";", q(&empty)))
            .contains("holds no token ids")
    );
    let words = dir.path().join("words.tokens");
    std::fs::write(&words, "1, two, 3").unwrap();
    assert!(
        refused(&mut s, &format!("LET w = TOKENS FROM \"{}\";", q(&words)))
            .contains("`two` is not a token id")
    );
    let missing = dir.path().join("missing.tokens");
    assert!(
        refused(&mut s, &format!("LET m = TOKENS FROM \"{}\";", q(&missing)))
            .contains("cannot read")
    );
}

#[test]
fn a_name_is_a_prompt_or_a_capture_never_both() {
    let fixture = Fixture::new();
    let mut s = fixture.session();
    run(&mut s, &format!("LET p = \"{PROMPT}\";"));
    assert!(refused(
        &mut s,
        "CAPTURE VALUES FROM p AT POSITION 1 HEAD L0H0 AS p;"
    )
    .contains("`p` already names a prompt"));
    run(
        &mut s,
        "CAPTURE VALUES FROM p AT POSITION 1 HEAD L0H0 AS v;",
    );
    assert!(refused(&mut s, "LET v = \"x\";").contains("`v` already names a capture"));
    assert!(refused(&mut s, "INFER v TOP 1;").contains("`v` is a capture, not a prompt"));
    assert!(refused(&mut s, "ATTENTION v HEAD L0H0;").contains("`v` is a capture, not a prompt"));
    assert!(refused(&mut s, "EXPORT CAPTURE p TO \"p.json\";")
        .contains("`p` is a prompt, not a capture"));
    assert!(refused(&mut s, "INFER nothing TOP 1;").contains("no prompt named `nothing`"));
    assert!(refused(&mut s, "INFER p WITH VALUES nothing;").contains("no capture named `nothing`"));
}

#[test]
fn use_keeps_prompts_and_drops_captures() {
    let fixture = Fixture::new();
    let mut s = fixture.session();
    assert!(has(&run(&mut s, "SHOW CAPTURES;"), "No captures"));
    run(&mut s, &format!("LET p = \"{PROMPT}\";"));
    run(
        &mut s,
        "CAPTURE KEYS FROM p AT POSITIONS (1, 2) HEADS (L0H0, L1H1) AS k;",
    );
    let shown = run(&mut s, "SHOW CAPTURES;");
    assert_eq!(
        shown,
        ["k  4 row(s): key L0H0@1, key L0H0@2, key L1H1@1, key L1H1@2  from prompt p"]
    );
    run(&mut s, &format!("USE \"{}\";", q(&fixture.container)));
    assert!(has(&run(&mut s, "SHOW CAPTURES;"), "No captures"));
    assert_eq!(run(&mut s, "SHOW PROMPTS;").len(), 1);
}

#[test]
fn export_writes_the_cli_capture_file_and_import_reads_it_back() {
    let fixture = Fixture::new();
    let mut s = fixture.session();
    run(
        &mut s,
        "CAPTURE VALUES FROM TOKENS (10, 11, 12) AT POSITION 1 HEADS (L0H1, L1H0) AS v;",
    );
    let out = fixture.path("v.json");
    assert_eq!(
        run(&mut s, &format!("EXPORT CAPTURE v TO \"{}\";", q(&out))),
        [format!("v -> {} (2 row(s))", out.display())]
    );
    let file: CacheRowCaptureFile =
        serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
    assert_eq!(file.run_id, "lql-capture-v");
    assert_eq!(file.captures.len(), 2);
    assert!(file
        .captures
        .iter()
        .all(|e| e.row == "value" && e.position == 1));
    assert!(file
        .captures
        .iter()
        .all(|e| e.values.len() == HEAD_DIM && e.hash_holds()));
    // Never overwritten, and only a .json.
    assert!(
        refused(&mut s, &format!("EXPORT CAPTURE v TO \"{}\";", q(&out))).contains("cannot create")
    );
    assert!(refused(&mut s, "EXPORT CAPTURE v TO \"v.npy\";").contains("writes a .json file"));

    run(&mut s, &format!("IMPORT CAPTURE w FROM \"{}\";", q(&out)));
    let shown = run(&mut s, "SHOW CAPTURES;");
    assert!(
        has(
            &shown,
            &format!(
                "w  2 row(s): value L0H1@1, value L1H0@1  from file {}",
                out.display()
            )
        ),
        "{shown:?}"
    );
    // Swapping in the same rows, from either name, computes the same thing.
    let with_v = run(&mut s, "INFER TOKENS (10, 11, 12) TOP 3 WITH VALUES v;");
    let with_w = run(&mut s, "INFER TOKENS (10, 11, 12) TOP 3 WITH VALUES w;");
    assert_eq!(with_v[1..], with_w[1..]);
}

#[test]
fn import_refuses_a_file_that_is_not_what_it_says() {
    let fixture = Fixture::new();
    let mut s = fixture.session();
    let write = |name: &str, text: &str| {
        let path = fixture.path(name);
        std::fs::write(&path, text).unwrap();
        format!(
            "IMPORT CAPTURE {} FROM \"{}\";",
            name.trim_end_matches(".json"),
            q(&path)
        )
    };
    let entry = |row: &str, sha: &str| {
        format!(
            r#"{{"run_id":"r","captures":[{{"row":"{row}","layer":0,"kv_head":0,"position":0,"sha256":"{sha}","values":[1.0]}}]}}"#
        )
    };
    let good = larql_vindex::format::vindex3::opplan::exec::intervene::vector_sha256(&[1.0]);
    assert!(
        refused(&mut s, &write("forged.json", &entry("value", "00")))
            .contains("is not what it says")
    );
    assert!(refused(&mut s, &write("odd.json", &entry("query", &good)))
        .contains("unknown cache row `query`"));
    assert!(refused(
        &mut s,
        &write("none.json", r#"{"run_id":"r","captures":[]}"#)
    )
    .contains("holds no rows"));
    assert!(
        refused(&mut s, &write("junk.json", "[1, 2]")).contains("is not a cache-row capture file")
    );
    assert!(
        refused(&mut s, "IMPORT CAPTURE x FROM \"no-such-file.json\";").contains("cannot read")
    );
    run(&mut s, &write("fine.json", &entry("value", &good)));
    run(&mut s, "LET taken = \"x\";");
    assert!(
        refused(&mut s, &write("taken.json", &entry("value", &good)))
            .contains("already names a prompt")
    );
}
