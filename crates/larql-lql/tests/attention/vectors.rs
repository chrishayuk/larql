//! Vector captures: one vector per position, read by `IMPORT CAPTURE` and named in a `FROM` value.

use larql_lql::{parse, run_batch_json_in, Session};
use larql_vindex::format::vindex3::opplan::exec::intervene::vector_sha256;
use serde_json::{json, Value};

use crate::support::*;

const POSITIONS: [usize; 3] = [0, 1, 2];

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

/// The residual leaving layer 0 at each position, which is layer 1's attention input.
fn layer_one_inputs(fixture: &Fixture, s: &mut Session) -> Vec<(usize, Vec<f32>)> {
    let out = fixture.path("x.json");
    run(
        s,
        "CAPTURE RESIDUAL FROM p AT POSITIONS (0, 1, 2) LAYER 0 AS x;",
    );
    run(s, &format!("EXPORT CAPTURE x TO \"{}\";", q(&out)));
    let file: Value = serde_json::from_str(&std::fs::read_to_string(out).unwrap()).unwrap();
    file["captures"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| {
            let values = e["values"].as_array().unwrap();
            (
                e["position"].as_u64().unwrap() as usize,
                values.iter().map(|v| v.as_f64().unwrap() as f32).collect(),
            )
        })
        .collect()
}

fn vectors_file(rows: &[(usize, Vec<f32>)]) -> Value {
    let captures: Vec<Value> = rows
        .iter()
        .map(|(p, v)| json!({"position": p, "values": v, "sha256": vector_sha256(v)}))
        .collect();
    json!({ "captures": captures })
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
fn a_points_own_values_put_back_are_the_run_and_others_are_not() {
    let fixture = Fixture::new();
    let mut s = session(&fixture);
    let x = layer_one_inputs(&fixture, &mut s);
    assert_eq!(x.iter().map(|(p, _)| *p).collect::<Vec<_>>(), POSITIONS);
    import(&fixture, &mut s, "own", &vectors_file(&x)).unwrap();
    let w = x[0].1.len();
    let shown = run(&mut s, "SHOW CAPTURES;");
    assert!(
        has(
            &shown,
            &format!("own  3 vector(s): {w} wide at positions 0-2")
        ),
        "{shown:?}"
    );

    let plain = logprob(&mut s, "");
    let at = "AT POSITIONS (0, 1, 2)";
    assert_eq!(
        logprob(
            &mut s,
            &format!(" WITH SITE attention.input LAYER 1 {at} FROM own")
        ),
        plain
    );
    // A name composes like any atom: x + a - a is x, to f32 rounding.
    let composed = logprob(
        &mut s,
        &format!(
            " WITH SITE attention.input LAYER 1 {at} FROM own + attention.write LAYER 0 - attention.write LAYER 0"
        ),
    );
    assert!(
        (composed.as_f64().unwrap() - plain.as_f64().unwrap()).abs() < 1e-5,
        "{composed} vs {plain}"
    );
    let half: Vec<(usize, Vec<f32>)> = x
        .iter()
        .map(|(p, v)| (*p, v.iter().map(|f| f * 0.5).collect()))
        .collect();
    import(&fixture, &mut s, "half", &vectors_file(&half)).unwrap();
    assert_ne!(
        logprob(
            &mut s,
            &format!(" WITH SITE attention.input LAYER 1 {at} FROM half")
        ),
        plain
    );
    assert_eq!(
        logprob(
            &mut s,
            &format!(" WITH SITE attention.input LAYER 1 {at} FROM 2 * half")
        ),
        plain
    );
    let lines = run(
        &mut s,
        "INFER p WITH SITE ffn.write LAYER 1 AT POSITION 2 FROM FFN SHARED (own);",
    );
    assert!(has(&lines, "from ffn shared(own)"), "{lines:?}");
    let back = fixture.path("own_back.json");
    let lines = run(&mut s, &format!("EXPORT CAPTURE own TO \"{}\";", q(&back)));
    assert!(has(&lines, "(3 vector(s))"), "{lines:?}");
}

#[test]
fn a_vector_capture_that_is_wrong_or_missing_a_position_is_refused() {
    let fixture = Fixture::new();
    let mut s = session(&fixture);
    let x = layer_one_inputs(&fixture, &mut s);

    let mut file = vectors_file(&x);
    file["captures"][1]["values"][0] = json!(123.0);
    let e = import(&fixture, &mut s, "a", &file).unwrap_err();
    assert!(e.contains("does not hash"), "{e}");
    let e = import(
        &fixture,
        &mut s,
        "b",
        &vectors_file(&[x[0].clone(), x[0].clone()]),
    )
    .unwrap_err();
    assert!(e.contains("appears twice"), "{e}");
    let e = import(
        &fixture,
        &mut s,
        "c",
        &vectors_file(&[x[0].clone(), (1, vec![0.0; 3])]),
    )
    .unwrap_err();
    assert!(e.contains("3 wide"), "{e}");
    let e = import(&fixture, &mut s, "d", &vectors_file(&[(0, vec![])])).unwrap_err();
    assert!(e.contains("at least one value"), "{e}");

    import(&fixture, &mut s, "first", &vectors_file(&x[..1])).unwrap();
    let e = refused(
        &mut s,
        "INFER p WITH SITE attention.input LAYER 1 AT POSITIONS (0, 1) FROM first;",
    );
    assert!(e.contains("no vector at position 1"), "{e}");
    import(
        &fixture,
        &mut s,
        "narrow",
        &vectors_file(&[(0, vec![1.0; 3])]),
    )
    .unwrap();
    let e = refused(
        &mut s,
        "INFER p WITH SITE attention.input LAYER 1 AT POSITION 0 FROM narrow;",
    );
    assert!(e.contains("3 wide"), "{e}");
    let e = refused(&mut s, "INFER p WITH SITE ffn.write LAYER 0 FROM p;");
    assert!(e.contains("is a prompt, not a capture"), "{e}");
    run(&mut s, "CAPTURE SITE ffn.write LAYER 0 FROM (p) MEAN AS m;");
    let e = refused(
        &mut s,
        "INFER p WITH SITE ffn.write LAYER 0 AT POSITION 0 FROM m;",
    );
    assert!(e.contains("not vectors by position"), "{e}");
    let e = refused(
        &mut s,
        "INFER p WITH SITE ffn.write LAYER 0 AT POSITION 0 FROM nothing;",
    );
    assert!(e.contains("no capture named `nothing`"), "{e}");

    // A name followed by LAYER is a point, and an unknown one is refused as a point.
    let e = parse("INFER p WITH SITE ffn.write LAYER 0 FROM own LAYER 1;").unwrap_err();
    assert!(e.to_string().contains("expected a point"), "{e}");
}
