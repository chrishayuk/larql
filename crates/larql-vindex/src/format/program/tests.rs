//! A1, A2 and B6: opening, describing, and refusing for the right reason.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use larql_program::{Limits, Tensor, Value};
use serde_json::{json, Value as Json};

use super::*;
use crate::format::filenames::INDEX_JSON;
use crate::format::generation::detect_generation;
use crate::format::vindex3::inspect::inspect_container;

const LIMITS: Limits = Limits {
    elements: 1 << 16,
    statements: 1000,
    depth: 6,
};

/// A lookup of two operands of different types, and a running count.
fn declaration() -> Json {
    json!({
        "program": {
            "regions": {"n": {"dtype": "i64", "shape": [], "growth": "fixed", "init": "zeros",
                              "reset": "sequence"}},
            "definitions": {"pair": {"params": ["a", "b"], "returns": ["c"],
                "body": [{"let": ["c"], "op": "add", "in": ["a", "b"]}]}},
            "entries": {"step": {
                "input": {"name": "x", "below": 3},
                "body": [
                    {"let": ["row"], "op": "take", "axis": 0, "in": ["@wide", "x"]},
                    {"let": ["k"], "op": "take", "axis": 0, "in": ["@keys", "x"]},
                    {"let": ["old"], "op": "read", "region": "n"},
                    {"let": ["new"], "op": "add", "in": ["old", "k"]},
                    {"op": "write", "region": "n", "in": ["new"]},
                    {"let": ["r"], "op": "cast", "to": "f64", "in": ["new"]},
                    {"let": ["y"], "op": "call", "def": "pair", "in": ["row", "r"]}
                ],
                "returns": ["y"]}},
            "observe": {"total": "new"}
        },
        "numerics": {"order": "ascending", "authority": "this test", "tolerance": "1e-12",
                     "class": "empirical"},
        "operands": {
            "keys": {"dtype": "i64", "shape": [3]},
            "spare": {"dtype": "f32", "shape": [1]},
            "wide": {"dtype": "f64", "shape": [3, 2]}
        },
        "carried": {"spare": "kept for identity"}
    })
}

fn operands() -> BTreeMap<String, Value> {
    let past = (1i64 << 53) + 1;
    let wide = vec![0.1, 0.2, 0.3, 0.4, 0.5, f64::MIN_POSITIVE];
    BTreeMap::from([
        (
            "keys".into(),
            Arc::new(Tensor::i64s(&[3], vec![past, -7, i64::MIN]).unwrap()),
        ),
        (
            "spare".into(),
            Arc::new(Tensor::f32s(&[1], vec![0.1]).unwrap()),
        ),
        (
            "wide".into(),
            Arc::new(Tensor::f64s(&[3, 2], wide).unwrap()),
        ),
    ])
}

fn words() -> Vec<String> {
    ["a", "é"].map(String::from).to_vec()
}

/// Two words and an end, for the three ids the program takes.
fn vocabulary(tokens: &[String]) -> Option<Vocabulary<'_>> {
    let special = BTreeMap::from([("end".to_string(), 2)]);
    Some(Vocabulary { tokens, special })
}

fn written() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    let words = words();
    let source = ProgramSource {
        model: "miniature",
        source: json!({"checkpoint": "none"}),
        declaration: serde_json::from_value(declaration()).unwrap(),
        operands: &operands(),
        vocabulary: vocabulary(&words),
    };
    write_program_container(dir.path(), source, LIMITS).unwrap();
    dir
}

fn why(root: &Path) -> String {
    let opened = ProgramContainer::open(root, LIMITS).and_then(|c| c.verify());
    opened.expect_err("refused").to_string()
}

fn edit(root: &Path, file: &str, change: impl Fn(&mut Json)) {
    let path = root.join(file);
    let mut j: Json = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    change(&mut j);
    std::fs::write(&path, serde_json::to_vec(&j).unwrap()).unwrap();
}

/// Edit the graph and make the index agree: the digest cannot be what refuses.
fn edit_graph(root: &Path, change: impl Fn(&mut Json)) {
    edit(root, "system_graph.json", change);
    let bytes = std::fs::read(root.join("system_graph.json")).unwrap();
    let digest = larql_program::identity::sha256(&bytes);
    edit(root, INDEX_JSON, |i| {
        i["system_graph_sha256"] = json!(digest)
    });
}

#[test]
fn what_is_written_opens_verifies_and_comes_back_bit_for_bit() {
    let dir = written();
    assert!(is_program_container(dir.path()).unwrap());
    let c = ProgramContainer::open(dir.path(), LIMITS).unwrap();
    c.verify().unwrap();
    for (name, value) in c.operands().unwrap() {
        assert!(value.same_bits(&operands()[&name]), "{name}");
    }
    assert_eq!(c.vocabulary().unwrap().unwrap(), words());
    assert_eq!(c.root(), dir.path());
}

#[test]
fn the_same_model_is_written_as_the_same_bytes() {
    let (a, b) = (written(), written());
    for file in [
        INDEX_JSON,
        "system_graph.json",
        "segments/operands.bin",
        "vocabulary.txt",
    ] {
        let read = |d: &tempfile::TempDir| std::fs::read(d.path().join(file)).unwrap();
        assert_eq!(read(&a), read(&b), "{file}");
    }
}

#[test]
fn inspection_names_everything_without_reading_an_operand() {
    let dir = written();
    std::fs::remove_file(dir.path().join("segments/operands.bin")).unwrap();
    let c = ProgramContainer::open(dir.path(), LIMITS).unwrap();
    let i = serde_json::to_value(c.inspect()).unwrap();
    assert_eq!(i["numerics"]["class"], "empirical");
    assert_eq!(i["operands"]["wide"]["dtype"], "f64");
    assert_eq!(i["regions"]["n"]["growth"], "fixed");
    assert_eq!(i["definitions"]["pair"]["calls"], 1);
    assert_eq!(i["definitions"]["pair"]["id"].as_str().unwrap().len(), 64);
    assert_eq!(i["entries"]["step"]["input"], "x below 3");
    assert_eq!(i["stages"]["total"], "new");
    assert_eq!(i["carried"]["spare"], "kept for identity");
    assert_eq!(i["vocabulary"], 2);
    assert_eq!(i["graph_covered"], true);
    assert!(c.verify().is_err());
}

/// B5: the surfaces that existed before refuse it, by version.
#[test]
fn the_ordinary_openers_refuse_it_as_an_unknown_version() {
    let dir = written();
    for e in [
        detect_generation(dir.path()).err().unwrap(),
        inspect_container(dir.path(), false).err().unwrap(),
    ] {
        assert!(e.to_string().contains("declares version 5"), "{e}");
    }
    // and a reader that never looks at the version cannot parse it either
    let text = std::fs::read_to_string(dir.path().join(INDEX_JSON)).unwrap();
    let blind = serde_json::from_str::<crate::format::vindex3::index::Vindex3Index>(&text);
    assert!(blind.unwrap_err().to_string().contains("missing field"));
}

/// B6: versions are never mixed.
#[test]
fn every_other_pairing_is_refused() {
    type Edit = fn(&Path);
    let cases: [(&str, Edit); 9] = [
        ("version Some(4)", |d| {
            edit(d, INDEX_JSON, |i| i["version"] = json!(4))
        }),
        ("version Some(6)", |d| {
            edit(d, INDEX_JSON, |i| i["version"] = json!(6))
        }),
        ("version None", |d| {
            edit(d, INDEX_JSON, |i| {
                i.as_object_mut().unwrap().remove("version");
            })
        }),
        ("missing field `system_graph_sha256`", |d| {
            edit(d, INDEX_JSON, |i| {
                i.as_object_mut().unwrap().remove("system_graph_sha256");
            })
        }),
        ("the index says \"\"", |d| {
            edit(d, INDEX_JSON, |i| i["system_graph_sha256"] = json!(""))
        }),
        ("schema Some(6)", |d| {
            edit_graph(d, |g| g["schema"] = json!(6))
        }),
        ("no other kind of component", |d| {
            edit_graph(d, |g| {
                let mut other = g["components"][0].clone();
                other["role"] = json!("primary_text");
                g["components"].as_array_mut().unwrap().push(other);
            })
        }),
        ("exactly one is supported", |d| {
            edit_graph(d, |g| g["components"] = json!([]))
        }),
        ("unknown field", |d| {
            edit(d, INDEX_JSON, |i| i["requires"] = json!([]))
        }),
    ];
    for (expected, change) in cases {
        let dir = written();
        change(dir.path());
        let e = why(dir.path());
        assert!(e.contains(expected), "{e:?} does not say {expected:?}");
    }
    // an ordinary index version over this graph is refused by the ordinary reader
    let dir = written();
    edit(dir.path(), INDEX_JSON, |i| i["version"] = json!(4));
    assert!(inspect_container(dir.path(), false).is_err());
}

#[test]
fn every_corrupted_byte_source_is_refused_for_its_own_reason() {
    type Edit = fn(&Path);
    fn flip(d: &Path, file: &str, from_end: usize) {
        let mut b = std::fs::read(d.join(file)).unwrap();
        let at = b.len() - from_end;
        b[at] ^= 1;
        std::fs::write(d.join(file), b).unwrap();
    }
    /// Rewrite the segment header and every digest above it.
    fn reseal(d: &Path, change: impl Fn(&mut Json, &mut Vec<u8>)) {
        let path = d.join("segments/operands.bin");
        let bytes = std::fs::read(&path).unwrap();
        let len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        let mut header: Json = serde_json::from_slice(&bytes[8..8 + len]).unwrap();
        let mut payload = bytes[8 + len..].to_vec();
        change(&mut header, &mut payload);
        let header = serde_json::to_vec(&header).unwrap();
        let mut out = (header.len() as u64).to_le_bytes().to_vec();
        out.extend(&header);
        out.extend(&payload);
        std::fs::write(&path, &out).unwrap();
        let sha = larql_program::identity::sha256;
        edit(d, INDEX_JSON, |i| {
            let s = &mut i["segments"]["operands"];
            s["segment_sha256"] = json!(sha(&out));
            s["payload_sha256"] = json!(sha(&payload));
            s["payload_bytes"] = json!(payload.len());
        });
    }
    let cases: [(&str, Edit); 17] = [
        ("system_graph.json hashes", |d| {
            flip(d, "system_graph.json", 2)
        }),
        ("segments/operands.bin hashes", |d| {
            flip(d, "segments/operands.bin", 1)
        }),
        ("vocabulary.txt hashes", |d| flip(d, "vocabulary.txt", 2)),
        ("payload is not", |d| {
            edit(d, INDEX_JSON, |i| {
                i["segments"]["operands"]["payload_bytes"] = json!(1)
            })
        }),
        ("tokens, not 4", |d| {
            edit(d, INDEX_JSON, |i| i["vocabulary"]["size"] = json!(4))
        }),
        ("once each", |d| {
            edit(d, INDEX_JSON, |i| {
                i["vocabulary"]["special"]["end"] = json!(1)
            })
        }),
        ("segments are", |d| {
            edit(d, INDEX_JSON, |i| {
                i["segments"]["more"] = i["segments"]["operands"].clone()
            })
        }),
        ("relative path", |d| {
            edit(d, INDEX_JSON, |i| i["system_graph"] = json!("../g.json"))
        }),
        ("form", |d| {
            edit(d, INDEX_JSON, |i| i["form"] = json!("other"))
        }),
        ("form", |d| edit_graph(d, |g| g["form"] = json!("other"))),
        ("in object", |d| {
            edit_graph(d, |g| g["components"][0]["operands"] = json!("x"))
        }),
        ("one for one", |d| {
            reseal(d, |h, _| h["tensors"][0]["name"] = json!("other"))
        }),
        ("stored as F32", |d| {
            reseal(d, |h, _| h["tensors"][0]["dtype"] = json!("F32"))
        }),
        ("not where it should be", |d| {
            reseal(d, |h, _| h["tensors"][1]["offset"] = json!(0))
        }),
        ("no operand claims", |d| reseal(d, |_, p| p.push(0))),
        ("the segment holds", |d| {
            reseal(d, |h, _| h["representation"] = json!("x@y"))
        }),
        ("program refused", |d| {
            edit_graph(d, |g| {
                g["components"][0]["declaration"]["program"]["observe"]["total"] = json!("gone")
            })
        }),
    ];
    for (expected, change) in cases {
        let dir = written();
        change(dir.path());
        let e = why(dir.path());
        assert!(e.contains(expected), "{e:?} does not say {expected:?}");
    }
    let short = written();
    reseal(short.path(), |_, p| {
        p.pop();
    });
    assert!(why(short.path()).contains("not where it should be"));
}

#[test]
fn a_container_that_would_not_open_is_never_written() {
    let write = |change: fn(&mut Json), operands: &BTreeMap<String, Value>, words: &[String]| {
        let dir = tempfile::tempdir().unwrap();
        let mut d = declaration();
        change(&mut d);
        let source = ProgramSource {
            model: "m",
            source: Json::Null,
            declaration: serde_json::from_value(d).unwrap(),
            operands,
            vocabulary: vocabulary(words),
        };
        let result = write_program_container(dir.path(), source, LIMITS);
        assert!(!dir.path().join(INDEX_JSON).exists());
        result.expect_err("refused").to_string()
    };
    let mut fewer = operands();
    fewer.remove("spare");
    let mut other = operands();
    other.insert("spare".into(), operands()["wide"].clone());
    let no_change: fn(&mut Json) = |_| {};
    assert!(write(|d| d["carried"] = json!({}), &operands(), &words()).contains("neither read"));
    assert!(write(no_change, &fewer, &words()).contains("not the operands declared"));
    assert!(write(no_change, &other, &words()).contains("not what is declared"));
    assert!(write(no_change, &operands(), &["a\nb".into()]).contains("line break"));
    let full = written();
    let source = ProgramSource {
        model: "m",
        source: Json::Null,
        declaration: serde_json::from_value(declaration()).unwrap(),
        operands: &operands(),
        vocabulary: None,
    };
    let again = write_program_container(full.path(), source, LIMITS);
    assert!(again.unwrap_err().to_string().contains("not empty"));
}
