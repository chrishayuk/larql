//! Every verb that derives one container from another, held to one rule: the
//! output carries what the source did, owns its own bytes, and the source
//! is left alone.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use super::*;
use crate::format::filenames::{GENERATION_CONFIG_JSON, INDEX_JSON, TOKENIZER_JSON};
use crate::format::vindex3::auxiliary_references::AuxiliaryReferences;
use crate::format::vindex3::compact::compact_container;
use crate::format::vindex3::compile::bake_container;
use crate::format::vindex3::fixtures::{dense_f32_model, encode_fixture_container};
use crate::format::vindex3::inspect::inspect_container;
use crate::format::vindex3::opplan::exec::operands::OperandOverrides;
use crate::format::vindex3::represent::{compile_representation, RepresentSpec};
use crate::format::vindex3::representation_attestations::RepresentationAttestations;

const REFERENCES: &str = "auxiliary_references.json";
const ATTESTATIONS: &str = "representation_attestations.json";

type Derive = fn(&Path, &Path) -> Result<(), VindexError>;

/// The verbs under test, by name.
const VERBS: [(&str, Derive); 3] = [
    ("compile", |src, out| {
        bake_container(src, &OperandOverrides::new(), out).map(drop)
    }),
    ("compact", |src, out| compact_container(src, out).map(drop)),
    ("represent", |src, out| {
        compile_representation(src, out, &RepresentSpec::nvfp4()).map(drop)
    }),
];

/// A container that names both optional tables and carries capability files.
fn source(tmp: &Path) -> PathBuf {
    let checkpoint = tmp.join("ckpt");
    std::fs::create_dir_all(&checkpoint).unwrap();
    let src = tmp.join("src.vindex3");
    encode_fixture_container(dense_f32_model, &checkpoint, &src, "target");
    let write = |name: &str, json: serde_json::Value| {
        std::fs::write(src.join(name), json.to_string()).unwrap()
    };
    write(
        REFERENCES,
        serde_json::to_value(AuxiliaryReferences::new(Vec::new())).unwrap(),
    );
    write(
        ATTESTATIONS,
        serde_json::to_value(RepresentationAttestations::new(Vec::new())).unwrap(),
    );
    write(TOKENIZER_JSON, serde_json::json!({"model": "kept"}));
    write(
        GENERATION_CONFIG_JSON,
        serde_json::json!({"eos_token_id": 7}),
    );
    let mut index: serde_json::Value =
        serde_json::from_slice(&std::fs::read(src.join(INDEX_JSON)).unwrap()).unwrap();
    index["auxiliary_references"] = REFERENCES.into();
    index["representation_attestations"] = ATTESTATIONS.into();
    write(INDEX_JSON, index);
    src
}

/// Every file under `root`, by relative path.
fn contents(root: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    let mut out = BTreeMap::new();
    let mut pending = vec![root.to_path_buf()];
    while let Some(dir) = pending.pop() {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                pending.push(path);
            } else {
                let name = path.strip_prefix(root).unwrap().to_path_buf();
                out.insert(name, std::fs::read(&path).unwrap());
            }
        }
    }
    out
}

#[test]
fn every_verb_carries_the_tables_and_capability_files() {
    for (verb, derive) in VERBS {
        let tmp = tempfile::tempdir().unwrap();
        let src = source(tmp.path());
        let out = tmp.path().join("out.vindex3");
        derive(&src, &out).unwrap_or_else(|e| panic!("{verb}: {e}"));
        for name in [
            REFERENCES,
            ATTESTATIONS,
            TOKENIZER_JSON,
            GENERATION_CONFIG_JSON,
        ] {
            assert_eq!(
                std::fs::read(out.join(name)).ok(),
                std::fs::read(src.join(name)).ok(),
                "{verb} must carry {name}"
            );
        }
        let defects = inspect_container(&out, true).unwrap().defects;
        assert!(defects.is_empty(), "{verb}: {defects:?}");
    }
}

/// The output's segments are hard links to the source's, so a second run
/// that wrote through the first run's output emptied the source.
#[test]
fn every_verb_refuses_an_output_it_already_wrote_and_touches_nothing() {
    for (verb, derive) in VERBS {
        let tmp = tempfile::tempdir().unwrap();
        let src = source(tmp.path());
        let out = tmp.path().join("out.vindex3");
        derive(&src, &out).unwrap_or_else(|e| panic!("{verb}: {e}"));
        let before = (contents(&src), contents(&out));

        assert!(derive(&src, &out).is_err(), "{verb} over its own output");
        assert!(derive(&src, &src).is_err(), "{verb} over its source");
        assert!(
            before == (contents(&src), contents(&out)),
            "{verb}: a refused run changed a container"
        );
    }
}

#[test]
fn every_verb_refuses_a_source_missing_a_table_it_names() {
    for (verb, derive) in VERBS {
        let tmp = tempfile::tempdir().unwrap();
        let src = source(tmp.path());
        std::fs::remove_file(src.join(REFERENCES)).unwrap();
        let out = tmp.path().join("out.vindex3");
        let err = derive(&src, &out).expect_err(verb).to_string();
        assert!(err.contains(REFERENCES), "{verb}: {err}");
        assert!(!out.exists(), "{verb} left a partial output");
    }
}

/// A Hugging Face cache holds each file as a relative link into `blobs/`.
/// Linking the link leaves one that points nowhere from the output.
#[cfg(unix)]
#[test]
fn every_verb_follows_a_cache_layouts_links() {
    for (verb, derive) in VERBS {
        let tmp = tempfile::tempdir().unwrap();
        let src = source(tmp.path());
        let blobs = tmp.path().join("blobs");
        std::fs::create_dir(&blobs).unwrap();
        for (i, entry) in std::fs::read_dir(src.join("segments")).unwrap().enumerate() {
            let segment = entry.unwrap().path();
            std::fs::rename(&segment, blobs.join(i.to_string())).unwrap();
            std::os::unix::fs::symlink(format!("../../blobs/{i}"), &segment).unwrap();
        }
        let out = tmp.path().join("elsewhere/deeper/out.vindex3");
        derive(&src, &out).unwrap_or_else(|e| panic!("{verb}: {e}"));
        for entry in std::fs::read_dir(out.join("segments")).unwrap() {
            let path = entry.unwrap().path();
            assert!(
                path.symlink_metadata().unwrap().is_file(),
                "{verb}: {} is still a link",
                path.display()
            );
        }
        assert!(
            inspect_container(&out, true).unwrap().is_coherent(),
            "{verb}"
        );
    }
}
