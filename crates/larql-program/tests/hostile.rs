//! A3: admission runs on untrusted declarations. It refuses; it never panics
//! and never allocates what was declared.
mod common;
use common::*;
use larql_program::admit;
use serde_json::{json, Value as Json};

fn good() -> Json {
    let mut p = declaration(
        vec![
            s("row", json!({"op": "take", "axis": 0}), "@table x"),
            s("held", json!({"op": "read", "region": "seen"}), ""),
            s("", json!({"op": "append", "region": "seen"}), "row"),
            s("n", op("length"), "held"),
            s("count", json!({"op": "cast", "to": "f64"}), "n"),
            s("scaled", call("twice"), "row"),
            s("y", op("add"), "scaled count"),
        ],
        json!({"twice": define("a", vec![s("b", op("add"), "a a")], "b")}),
        json!({"table": {"dtype": "f64", "shape": [100, 4]}}),
    );
    p["program"]["regions"] = json!({"seen": {
        "dtype": "f64", "shape": [4], "growth": "append", "init": "empty",
        "reset": "sequence", "limit": 3
    }});
    p["program"]["observe"] = json!({"scaled": "scaled", "inside": "twice/b"});
    p
}

#[test]
fn the_good_one_is_admitted_and_described() {
    let a = admitted(&good());
    assert_eq!(a.report().operations["call twice"], 1);
    assert!(a.report().operands_read.contains("table"));
    assert!(a.report().values.contains_key("step:twice/b"));
}

#[test]
fn enormous_and_wrapping_shapes_are_refused() {
    let huge = usize::MAX / 2;
    for shape in [
        json!([huge]),
        json!([huge, 4]),
        json!([1u64 << 40, 1u64 << 40]),
        json!([0, huge, huge]),
    ] {
        let mut p = good();
        p["operands"]["table"]["shape"] = shape.clone();
        let mut r = good();
        r["program"]["regions"]["seen"]["shape"] = shape.clone();
        // a zero extent makes a product of 0: harmless, but it must not panic
        for e in [refusal(&p), refusal(&r)] {
            assert!(!e.is_empty(), "{shape}");
        }
    }
    let mut p = good();
    p["program"]["regions"]["seen"]["limit"] = json!(huge);
    assert!(refusal(&p).contains("limit"), "{}", refusal(&p));
}

#[test]
fn results_too_large_to_hold_are_refused_before_they_exist() {
    for (op, args) in [
        (
            json!({"op": "contract", "spec": "ij,kl->ijkl"}),
            "@table @table",
        ),
        (json!({"op": "reshape", "shape": [usize::MAX, 2]}), "@table"),
    ] {
        let mut p = good();
        let body = p["program"]["entries"]["step"]["body"]
            .as_array_mut()
            .unwrap();
        body.push(s("big", op, args));
        let e = refusal(&p);
        assert!(e.contains("more than") || e.contains("fill"), "{e}");
    }
    let mut p = good();
    let body = p["program"]["entries"]["step"]["body"]
        .as_array_mut()
        .unwrap();
    body.push(s("ones", json!({"op": "take", "axis": 1}), "@table x"));
    body.push(s("k", json!({"op": "bucket", "edges": [1]}), "x"));
    body.push(s(
        "g",
        json!({"op": "group", "func": "sum", "size": usize::MAX}),
        "ones k",
    ));
    assert!(!refusal(&p).is_empty());
}

/// Each level calls the next twice: 2^40 statements from 40 definitions.
#[test]
fn definitions_that_expand_exponentially_are_refused_quickly() {
    let mut defs = serde_json::Map::new();
    for i in 0..40 {
        let next = format!("d{}", i + 1);
        let twice = |out: &str, arg: &str, label: &str| {
            let mut c = s(out, call(&next), arg);
            c["as"] = json!(label);
            c
        };
        defs.insert(
            format!("d{i}"),
            define("a", vec![twice("b", "a", "p"), twice("c", "b", "q")], "c"),
        );
    }
    defs.insert(
        "d40".into(),
        define("a", vec![s("b", op("add"), "a a")], "b"),
    );
    let p = declaration(vec![s("y", call("d0"), "x")], Json::Object(defs), json!({}));
    let mut wide = LIMITS;
    wide.depth = 100;
    let e = admit(parse(&p).unwrap(), wide).unwrap_err();
    assert!(is_limit(&e) && e.to_string().contains("statements"), "{e}");
    let e = admit(parse(&p).unwrap(), LIMITS).unwrap_err();
    assert!(is_limit(&e) && e.to_string().contains("deeper"), "{e}");
}

/// Every edit, and a word its refusal must contain.
#[test]
fn each_fault_is_refused_for_its_own_reason() {
    type Edit = fn(&mut Json);
    let cases: [(&str, Edit); 24] = [
        ("unknown variant", |p| step(p)[6]["op"] = json!("attention")),
        ("unknown field", |p| p["program"]["extra"] = json!(1)),
        ("unknown field", |p| {
            p["operands"]["table"]["codec"] = json!("q4")
        }),
        ("not defined", |p| {
            step(p)[6]["in"] = json!(["scaled", "nothing"])
        }),
        ("not declared", |p| {
            step(p)[0]["in"] = json!(["@other", "x"])
        }),
        ("never called", |p| {
            p["program"]["observe"] = json!({});
            step(p)[5] = s("scaled", op("add"), "row row")
        }),
        ("defined twice", |p| step(p)[4]["let"] = json!(["row"])),
        ("never written", |p| {
            step(p).remove(2);
        }),
        ("no value at", |p| {
            p["program"]["observe"]["scaled"] = json!("twice/z")
        }),
        ("neither read nor listed", |p| {
            p["operands"]["spare"] = json!({"dtype": "f32", "shape": [1]})
        }),
        ("without a reason", |p| {
            p["operands"]["spare"] = json!({"dtype": "f32", "shape": [1]});
            p["carried"] = json!({"spare": " "});
        }),
        ("but is read", |p| p["carried"] = json!({"table": "kept"})),
        ("is not declared", |p| {
            p["carried"] = json!({"ghost": "kept"})
        }),
        ("must be a parameter", |p| {
            p["program"]["definitions"]["twice"]["body"][0]["in"] = json!(["a", "@table"])
        }),
        ("pure", |p| {
            p["program"]["definitions"]["twice"]["body"] =
                json!([s("b", json!({"op": "read", "region": "seen"}), "")])
        }),
        ("takes 1 inputs", |p| {
            step(p)[5]["in"] = json!(["row", "row"])
        }),
        ("results bound", |p| {
            step(p)[5]["let"] = json!(["scaled", "other"])
        }),
        ("does not fit its growth", |p| {
            p["program"]["regions"]["seen"]["init"] = json!("zeros")
        }),
        ("reset", |p| {
            p["program"]["regions"]["seen"]["reset"] = json!("never")
        }),
        ("a limit is positive", |p| {
            p["program"]["regions"]["seen"]["limit"] = json!(0)
        }),
        ("another type", |p| {
            p["program"]["regions"]["seen"]["dtype"] = json!("f32")
        }),
        ("is not a F64", |p| {
            step(p)[4] = s("count", lit("f64", "inf"), "")
        }),
        ("not defined", |p| {
            p["numerics"]["order"] = json!("pairwise")
        }),
        ("exact, but", |p| {
            p["numerics"]["class"] = json!("exact");
            p["numerics"]["tolerance"] = json!("1e-9");
        }),
    ];
    for (i, (why, edit)) in cases.iter().enumerate() {
        let mut p = good();
        edit(&mut p);
        let e = refusal(&p);
        assert!(e.contains(why), "case {i}: {e:?} does not say {why:?}");
    }
}

fn step(p: &mut Json) -> &mut Vec<Json> {
    p["program"]["entries"]["step"]["body"]
        .as_array_mut()
        .unwrap()
}

#[test]
fn entries_are_checked_by_what_they_accept() {
    let entry = |only: Json| {
        let mut e = good()["program"]["entries"]["step"].clone();
        e["input"]["only"] = only;
        e
    };
    for (name, e, why) in [
        ("end", entry(json!(100)), "out of range"),
        ("other", entry(Json::Null), "not defined"),
        ("begin", entry(Json::Null), "begin takes no input"),
    ] {
        let mut p = good();
        p["program"]["entries"][name] = e;
        assert!(refusal(&p).contains(why), "{name}: {}", refusal(&p));
    }
    let mut p = good();
    p["program"]["entries"] = json!({ "begin": { "body": [], "returns": [] } });
    assert!(refusal(&p).contains("no step entry"));
}

/// Leaving the class out must never read as exact.
#[test]
fn an_undeclared_class_is_unqualified() {
    let a = admitted(&good());
    let class = a.declaration().numerics.class;
    assert_eq!(class, larql_program::ir::Class::Unqualified);
}
