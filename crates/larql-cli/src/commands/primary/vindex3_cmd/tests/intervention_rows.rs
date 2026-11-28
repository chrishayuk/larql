//! V3-INTERVENE-3/4's declaration form and cache-row capture file, end to end
//! through `load_plan` without a model: a capture written, read back with
//! its hash checked, a literal and a captured `replace`, a `zero`, and the
//! refusals a declaration author meets.

use std::path::Path;

use larql_vindex::format::vindex3::opplan::exec::intervene::VectorProvenance;
use larql_vindex::format::vindex3::opplan::exec::intervene_rows::{
    CacheRow, CacheRowCapture, CacheRowKind,
};

use super::super::intervention::load_plan;
use super::super::intervention_rows::{
    read_cache_row_capture, write_cache_row_capture, CacheRowCapturedRef,
};

fn declare(dir: &Path, body: &str) -> Result<usize, String> {
    let path = dir.join("decl.json");
    std::fs::write(&path, format!("{{\"interventions\":[{body}]}}")).unwrap();
    load_plan(&path)
        .map(|(_, heads)| heads.cache_rows().declared())
        .map_err(|e| e.to_string())
}

#[test]
fn a_capture_file_round_trips_and_feeds_a_replace() {
    let dir = tempfile::tempdir().unwrap();
    let capture = CacheRowCapture::at([]);
    let missing = write_cache_row_capture(
        &dir.path().join("v.json"),
        "donor",
        &capture,
        &[(CacheRow::Value, 5, 5, 6)],
    );
    assert!(missing.unwrap_err().to_string().contains("never reached"));

    let file = r#"{"run_id":"donor","captures":[{"layer":5,"kv_head":5,"position":6,
        "sha256":"SHA","values":[0.5,-1.0]}]}"#;
    let sha = larql_vindex::format::vindex3::opplan::exec::intervene::vector_sha256(&[0.5, -1.0]);
    std::fs::write(dir.path().join("v.json"), file.replace("SHA", &sha)).unwrap();
    let reference = CacheRowCapturedRef {
        file: "v.json".into(),
        layer: 5,
        kv_head: 5,
        position: 6,
        row: None,
    };
    let (run, values) = read_cache_row_capture(&reference, dir.path()).unwrap();
    assert_eq!((run.as_str(), values), ("donor", vec![0.5, -1.0]));

    let entry = r#"{"layer":5,"kv_head":5,"positions":[6],"kind":"replace",
        "vector":{"file":"v.json","layer":5,"kv_head":5,"position":6}}"#;
    assert_eq!(declare(dir.path(), entry), Ok(1));
    let (_, heads) = load_plan(&dir.path().join("decl.json")).unwrap();
    let row = &heads.cache_rows().rows()[0];
    assert_eq!(row.kind(), CacheRowKind::Replace);
    assert!(matches!(
        row.provenance(),
        Some(VectorProvenance::CapturedCacheRow { run_id, position: 6, .. }) if run_id == "donor"
    ));

    let absent = CacheRowCapturedRef {
        position: 7,
        ..reference.clone()
    };
    assert!(read_cache_row_capture(&absent, dir.path())
        .unwrap_err()
        .to_string()
        .contains("holds no value row"));
    std::fs::write(dir.path().join("v.json"), file.replace("SHA", "00")).unwrap();
    assert!(read_cache_row_capture(&reference, dir.path())
        .unwrap_err()
        .to_string()
        .contains("not what it says"));
}

#[test]
fn declarations_resolve_or_refuse_by_name() {
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    let zero = r#"{"layer":1,"kv_head":0,"positions":[2],"kind":"zero"}"#;
    assert_eq!(declare(d, zero), Ok(1));
    let literal = r#"{"layer":1,"kv_head":0,"positions":[2],"kind":"replace","vector":[1.0,2.0]}"#;
    assert_eq!(declare(d, literal), Ok(1));

    for (body, says) in [
        (
            r#"{"layer":1,"kv_head":0,"head":0,"positions":[2],"kind":"zero"}"#,
            "more than one",
        ),
        (r#"{"layer":1,"positions":[2],"kind":"zero"}"#, "none of"),
        (
            r#"{"layer":1,"kv_head":0,"positions":[2],"kind":"scale"}"#,
            "unknown cache-row",
        ),
        (
            r#"{"layer":1,"kv_head":0,"positions":[2],"kind":"zero","factor":2.0}"#,
            "no `factor`",
        ),
        (
            r#"{"layer":1,"kv_head":0,"positions":[2],"kind":"zero","vector":[1.0]}"#,
            "no vector",
        ),
        (
            r#"{"layer":1,"kv_head":0,"positions":[2],"kind":"replace"}"#,
            "needs a `vector`",
        ),
        (
            r#"{"layer":1,"kv_head":0,"positions":[2],"kind":"replace","vector":[1.0],"sha256":"00"}"#,
            "claims sha256",
        ),
        (
            r#"{"layer":1,"kv_head":0,"positions":[2],"kind":"replace",
                "vector":{"file":"h.json","layer":1,"head":0,"position":2}}"#,
            "need a cache-row capture",
        ),
        (
            r#"{"layer":1,"head":0,"positions":[2],"kind":"replace",
                "vector":{"file":"v.json","layer":1,"kv_head":0,"position":2}}"#,
            "or value capture",
        ),
        (
            r#"{"layer":1,"site":"attention","positions":[2],"kind":"replace",
                "vector":{"file":"v.json","layer":1,"kv_head":0,"position":2}}"#,
            "head or value capture",
        ),
    ] {
        let refused = declare(d, body).unwrap_err();
        assert!(refused.contains(says), "{body}: {refused}");
    }
}

/// V3-INTERVENE-4: `row: key` on entries, references and capture entries;
/// K3 at the CLI (a captured key moved to another position refuses).
#[test]
fn key_rows_resolve_with_their_position_binding() {
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    let sha = larql_vindex::format::vindex3::opplan::exec::intervene::vector_sha256(&[2.0, 3.0]);
    let file = format!(
        r#"{{"run_id":"donor","captures":[{{"row":"key","layer":5,"kv_head":5,"position":6,"sha256":"{sha}","values":[2.0,3.0]}}]}}"#
    );
    std::fs::write(d.join("k.json"), file).unwrap();
    let here = r#"{"layer":5,"kv_head":5,"row":"key","positions":[6],"kind":"replace",
        "vector":{"file":"k.json","layer":5,"kv_head":5,"position":6,"row":"key"}}"#;
    assert_eq!(declare(d, here), Ok(1));
    let (_, heads) = load_plan(&d.join("decl.json")).unwrap();
    assert_eq!(heads.cache_rows().rows()[0].row(), CacheRow::Key);

    for (body, says) in [
        (
            r#"{"layer":5,"kv_head":5,"row":"key","positions":[7],"kind":"replace",
                "vector":{"file":"k.json","layer":5,"kv_head":5,"position":6,"row":"key"}}"#,
            "only at position",
        ),
        (
            r#"{"layer":5,"kv_head":5,"row":"key","positions":[6],"kind":"replace",
                "vector":{"file":"k.json","layer":5,"kv_head":5,"position":6}}"#,
            "holds no value row",
        ),
        (
            r#"{"layer":5,"kv_head":5,"row":"query","positions":[6],"kind":"zero"}"#,
            "unknown cache row",
        ),
    ] {
        let refused = declare(d, body).unwrap_err();
        assert!(refused.contains(says), "{body}: {refused}");
    }
    let capture = CacheRowCapture::at([]);
    let missing = write_cache_row_capture(
        &d.join("x.json"),
        "r",
        &capture,
        &[(CacheRow::Key, 1, 0, 2)],
    );
    assert!(missing.unwrap_err().to_string().contains("key 1:0:2"));
}
