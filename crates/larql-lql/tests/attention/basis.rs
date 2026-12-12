//! `PROJECT(<value> ONTO <basis>)` and basis captures read by `IMPORT CAPTURE`.

use larql_lql::{parse, run_batch_json_in, Session};
use larql_vindex::format::vindex3::opplan::exec::intervene::vector_sha256;
use serde_json::{json, Value};

use crate::support::*;

fn session(fixture: &Fixture) -> Session {
    let mut s = fixture.session();
    run(&mut s, &format!("LET p = \"{PROMPT}\";"));
    s
}

fn logprob(s: &mut Session, with: &str) -> Value {
    let outcome = run_batch_json_in(s, &format!("INFER p PROBE (\"Paris\"){with};"));
    assert_eq!(outcome.exit_code(), 0, "{:?}", outcome.lines);
    let record: Value = serde_json::from_str(&outcome.lines[0]).unwrap();
    record["data"]["runs"][0]["probes"][0]["logprob"].clone()
}

/// The model's width, read from a mean the session takes.
fn width(fixture: &Fixture, s: &mut Session) -> usize {
    let out = fixture.path("width.json");
    run(s, "CAPTURE SITE ffn.write LAYER 0 FROM (p) MEAN AS w;");
    run(s, &format!("EXPORT CAPTURE w TO \"{}\";", q(&out)));
    let file: Value = serde_json::from_str(&std::fs::read_to_string(out).unwrap()).unwrap();
    file["captures"][0]["values"].as_array().unwrap().len()
}

fn basis_file(rows: &[Vec<f32>]) -> Value {
    let captures: Vec<Value> = rows
        .iter()
        .enumerate()
        .map(|(i, r)| json!({"direction": i, "values": r, "sha256": vector_sha256(r)}))
        .collect();
    json!({ "captures": captures })
}

fn unit(width: usize, i: usize) -> Vec<f32> {
    (0..width).map(|j| if j == i { 1.0 } else { 0.0 }).collect()
}

fn import(fixture: &Fixture, s: &mut Session, name: &str, file: &Value) -> Result<(), String> {
    let path = fixture.path(&format!("{name}.json"));
    std::fs::write(&path, file.to_string()).unwrap();
    let outcome = run_batch_json_in(s, &format!("IMPORT CAPTURE {name} FROM \"{}\";", q(&path)));
    if outcome.exit_code() == 0 {
        Ok(())
    } else {
        Err(outcome.lines.join("\n"))
    }
}

#[test]
fn a_full_basis_projects_to_the_run_and_a_partial_one_does_not() {
    let fixture = Fixture::new();
    let mut s = session(&fixture);
    let w = width(&fixture, &mut s);
    import(
        &fixture,
        &mut s,
        "full",
        &basis_file(&(0..w).map(|i| unit(w, i)).collect::<Vec<_>>()),
    )
    .unwrap();
    import(&fixture, &mut s, "one", &basis_file(&[unit(w, 0)])).unwrap();
    let shown = run(&mut s, "SHOW CAPTURES;");
    assert!(
        has(&shown, &format!("full  {w} direction(s): {w} wide")),
        "{shown:?}"
    );
    let plain = logprob(&mut s, "");
    let own = "FFN(ffn.input LAYER 1)";
    assert_eq!(
        logprob(
            &mut s,
            &format!(" WITH SITE ffn.write LAYER 1 FROM PROJECT({own} ONTO full)")
        ),
        plain
    );
    assert_ne!(
        logprob(
            &mut s,
            &format!(" WITH SITE ffn.write LAYER 1 FROM PROJECT({own} ONTO one)")
        ),
        plain
    );
    let lines = run(
        &mut s,
        "INFER p WITH SITE ffn.input LAYER 1 FROM PROJECT(attention.input LAYER 1 ONTO full);",
    );
    assert!(
        has(&lines, "from project(attention.input L1 onto full)"),
        "{lines:?}"
    );
}

#[test]
fn a_basis_that_is_not_one_or_is_used_as_something_else_is_refused() {
    let fixture = Fixture::new();
    let mut s = session(&fixture);
    let w = width(&fixture, &mut s);
    let mut skewed = unit(w, 1);
    skewed[0] = 0.5;
    let e = import(&fixture, &mut s, "a", &basis_file(&[unit(w, 0), skewed])).unwrap_err();
    assert!(e.contains("not orthonormal"), "{e}");
    let mut file = basis_file(&[unit(w, 0)]);
    file["captures"][0]["values"][1] = json!(0.25);
    let e = import(&fixture, &mut s, "b", &file).unwrap_err();
    assert!(e.contains("does not hash"), "{e}");
    let mut file = basis_file(&[unit(w, 0)]);
    file["captures"][0]["direction"] = json!(3);
    let e = import(&fixture, &mut s, "c", &file).unwrap_err();
    assert!(e.contains("in order"), "{e}");

    import(&fixture, &mut s, "one", &basis_file(&[unit(w, 0)])).unwrap();
    let e = refused(
        &mut s,
        "INFER p WITH SITE ffn.write LAYER 0 FROM PROJECT(ZERO ONTO w);",
    );
    assert!(e.contains("not a basis"), "{e}");
    let e = refused(&mut s, "INFER p WITH SITE ffn.write LAYER 0 USING one;");
    assert!(e.contains("not a site mean"), "{e}");
    let e = parse("INFER p WITH SITE ffn.write LAYER 0 FROM PROJECT(ZERO one);").unwrap_err();
    assert!(e.to_string().contains("ONTO"), "{e}");
}
