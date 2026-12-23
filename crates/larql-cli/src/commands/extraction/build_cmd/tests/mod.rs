//! `larql build` end to end: the output is opened as a cold process would.

use std::collections::BTreeMap;
use std::path::Path;

use super::*;
use larql_vindex::ndarray::Array2;
use larql_vindex::patch::core::{encode_gate_vector, PatchDownMeta};
use larql_vindex::{
    FeatureMeta, KnnStore, PatchOp, SilentLoadCallbacks, VectorIndex, VindexConfig, VindexPatch,
};

const LAYERS: usize = 2;
const FEATURES: usize = 3;
const HIDDEN: usize = 4;
const MODEL: &str = "test/build-cmd";
const BASE: &str = "base.vindex";
const TOKENS: [&str; 8] = [
    "unk", "Paris", "French", "Berlin", "London", "Acme", "Globex", "Lyon",
];

fn token_id(token: &str) -> u32 {
    TOKENS
        .iter()
        .position(|t| *t == token)
        .expect("known token") as u32
}

/// A workspace holding a browse-level base vindex: gates, metadata,
/// embeddings and a word-level tokenizer.
fn workspace() -> tempfile::TempDir {
    let root = tempfile::tempdir().unwrap();
    let base = root.path().join(BASE);
    std::fs::create_dir(&base).unwrap();
    let gates = (0..LAYERS)
        .map(|layer| {
            Some(Array2::from_shape_fn((FEATURES, HIDDEN), |(f, h)| {
                (layer * FEATURES + f + h) as f32 * 0.1
            }))
        })
        .collect();
    let metas = (0..LAYERS)
        .map(|_| {
            let slots = ["Paris", "French", "Berlin"].map(|token| {
                Some(FeatureMeta {
                    top_token: token.into(),
                    top_token_id: token_id(token),
                    c_score: 0.5,
                    top_k: vec![],
                })
            });
            Some(slots.to_vec())
        })
        .collect();
    let mut config = VindexConfig {
        version: 2,
        model: MODEL.into(),
        family: "synthetic".into(),
        num_layers: LAYERS,
        hidden_size: HIDDEN,
        intermediate_size: FEATURES,
        vocab_size: TOKENS.len(),
        embed_scale: 1.0,
        down_top_k: 1,
        ..Default::default()
    };
    VectorIndex::new(gates, metas, LAYERS, HIDDEN)
        .save_vindex(&base, &mut config)
        .unwrap();
    let embeddings: Vec<u8> = (0..TOKENS.len() * HIDDEN)
        .flat_map(|i| (((i * 7) % 5) as f32 + 1.0).to_le_bytes())
        .collect();
    std::fs::write(base.join("embeddings.bin"), embeddings).unwrap();
    let vocab: BTreeMap<&str, u32> = TOKENS.iter().map(|t| (*t, token_id(t))).collect();
    let tokenizer = serde_json::json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
        "normalizer": null, "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": null, "decoder": null,
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "unk"},
    });
    std::fs::write(base.join("tokenizer.json"), tokenizer.to_string()).unwrap();
    root
}

fn save_patch(root: &Path, name: &str, operations: Vec<PatchOp>) {
    VindexPatch {
        version: 1,
        base_model: MODEL.into(),
        base_checksum: None,
        created_at: String::new(),
        description: None,
        author: None,
        tags: Vec::new(),
        operations,
    }
    .save(&root.join(name))
    .unwrap();
}

fn slot_insert(layer: usize, feature: usize, target: &str) -> PatchOp {
    PatchOp::Insert {
        layer,
        feature,
        relation: Some("capital".into()),
        entity: "Globex".into(),
        target: target.into(),
        confidence: Some(0.75),
        gate_vector_b64: Some(encode_gate_vector(&[1.0, 2.0, 3.0, 4.0])),
        up_vector_b64: None,
        down_vector_b64: None,
        down_meta: Some(PatchDownMeta {
            top_token: target.into(),
            top_token_id: token_id(target),
            c_score: 0.75,
        }),
    }
}

fn build_with(
    root: &Path,
    vindexfile: &str,
    change: impl FnOnce(&mut BuildArgs),
) -> Result<(), String> {
    std::fs::write(root.join(VINDEXFILE), vindexfile).unwrap();
    let mut args = BuildArgs {
        dir: root.to_path_buf(),
        stage: None,
        output: Some(root.join("out")),
        compile: None,
    };
    change(&mut args);
    run(args).map_err(|e| e.to_string())
}

fn build(root: &Path, vindexfile: &str) -> Result<(), String> {
    build_with(root, vindexfile, |_| {})
}

fn load(dir: &Path) -> VectorIndex {
    VectorIndex::load_vindex(dir, &mut SilentLoadCallbacks).expect("the output loads")
}

/// The facts of a built vindex's retrieval store, as (entity, relation, target).
fn facts(dir: &Path) -> Vec<(String, String, String)> {
    let path = dir.join("knn_store.bin");
    if !path.exists() {
        return Vec::new();
    }
    KnnStore::load(&path)
        .unwrap()
        .ordered_entries()
        .into_iter()
        .map(|(_, e)| (e.entity.clone(), e.relation.clone(), e.target_token.clone()))
        .collect()
}

fn fact(entity: &str, relation: &str, target: &str) -> (String, String, String) {
    (entity.into(), relation.into(), target.into())
}

fn bytes_of(dir: &Path) -> BTreeMap<String, Vec<u8>> {
    std::fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap())
        .map(|entry| {
            let name = entry.file_name().into_string().unwrap();
            (name, std::fs::read(entry.path()).unwrap())
        })
        .collect()
}

#[test]
fn a_build_loads_and_keeps_every_edit_and_its_base_is_untouched() {
    let root = workspace();
    let base = root.path().join(BASE);
    let before = bytes_of(&base);
    save_patch(
        root.path(),
        "edits.vlp",
        vec![
            slot_insert(1, 2, "Lyon"),
            PatchOp::InsertKnn {
                layer: 0,
                entity: "Globex".into(),
                relation: "hq".into(),
                target: "Berlin".into(),
                target_id: token_id("Berlin"),
                confidence: Some(1.0),
                key_vector_b64: encode_gate_vector(&[0.0, 1.0, 0.0, 0.0]),
            },
        ],
    );
    build(
        root.path(),
        "FROM ./base.vindex\nPATCH ./edits.vlp\nINSERT (\"Acme\", \"hq\", \"London\")\n",
    )
    .unwrap();

    let out = root.path().join("out");
    let built = load(&out);
    let edited = built.feature_meta(1, 2).unwrap();
    assert_eq!(edited.top_token_id, token_id("Lyon"));
    assert_eq!(edited.c_score, 0.75);
    assert_eq!(built.gate_vector(1, 2).unwrap(), [1.0, 2.0, 3.0, 4.0]);
    // A slot no edit names keeps the base's record and gate.
    assert_eq!(
        built.feature_meta(1, 1).unwrap().top_token_id,
        token_id("French")
    );
    assert_eq!(built.gate_vector(0, 0), load(&base).gate_vector(0, 0));

    let mut stored = facts(&out);
    stored.sort();
    assert_eq!(
        stored,
        [fact("Acme", "hq", "London"), fact("Globex", "hq", "Berlin")]
    );
    // The files a loader needs beside the index came along.
    let embeddings = larql_vindex::load_vindex_embeddings(&out).unwrap().0;
    assert_eq!(embeddings.shape(), [TOKENS.len(), HIDDEN]);
    larql_vindex::load_vindex_tokenizer(&out).unwrap();
    assert!(bytes_of(&base) == before, "the build changed its base");
}

#[test]
fn a_delete_takes_back_what_an_insert_or_a_patch_installed() {
    let root = workspace();
    save_patch(root.path(), "edits.vlp", vec![slot_insert(0, 1, "Lyon")]);
    build(
        root.path(),
        "FROM ./base.vindex\nPATCH ./edits.vlp\n\
         INSERT (\"Acme\", \"hq\", \"London\")\nINSERT (\"Acme\", \"ceo\", \"French\")\n\
         DELETE (\"Acme\", \"hq\", \"London\")\nDELETE (\"Globex\", \"capital\", \"Lyon\")\n",
    )
    .unwrap();
    let out = root.path().join("out");
    assert_eq!(facts(&out), [fact("Acme", "ceo", "French")]);
    let built = load(&out);
    assert!(built.feature_meta(0, 1).is_none(), "the slot was deleted");
    assert!(built.feature_meta(0, 0).is_some());
}

#[test]
fn a_stage_builds_on_the_shared_directives() {
    let root = workspace();
    let text = "FROM ./base.vindex\nINSERT (\"Acme\", \"hq\", \"London\")\n\n\
                STAGE prod\n  INSERT (\"Globex\", \"hq\", \"Paris\")\n";
    build_with(root.path(), text, |args| {
        args.stage = Some("prod".into());
        args.output = None;
    })
    .unwrap();
    let out = root.path().join("build").join("vindex");
    assert_eq!(facts(&out).len(), 2);
}

#[test]
fn a_build_never_writes_over_its_base_or_an_existing_output() {
    let root = workspace();
    let base = root.path().join(BASE);
    let before = bytes_of(&base);
    let text = "FROM ./base.vindex\nINSERT (\"Acme\", \"hq\", \"London\")\n";
    for output in [base.clone(), base.join("inside"), root.path().to_path_buf()] {
        build_with(root.path(), text, |args| args.output = Some(output)).unwrap_err();
    }
    build(root.path(), text).unwrap();
    let built = bytes_of(&root.path().join("out"));
    let err = build(root.path(), text).unwrap_err();
    assert!(err.contains("not empty"), "{err}");
    assert!(bytes_of(&root.path().join("out")) == built);
    assert!(bytes_of(&base) == before, "the build changed its base");
}

#[test]
fn what_a_build_cannot_do_is_refused_by_name_and_writes_nothing() {
    let root = workspace();
    let mut foreign = VindexPatch {
        version: 1,
        base_model: "test/other".into(),
        base_checksum: None,
        created_at: String::new(),
        description: None,
        author: None,
        tags: Vec::new(),
        operations: vec![slot_insert(0, 0, "Lyon")],
    };
    foreign.save(&root.path().join("foreign.vlp")).unwrap();
    // A record the metadata file cannot hold: new text under the old id.
    foreign.base_model = MODEL.into();
    foreign.operations = vec![PatchOp::Update {
        layer: 0,
        feature: 0,
        gate_vector_b64: None,
        up_vector_b64: None,
        down_vector_b64: None,
        down_meta: Some(PatchDownMeta {
            top_token: "renamed".into(),
            top_token_id: token_id("Paris"),
            c_score: 0.5,
        }),
    }];
    foreign.save(&root.path().join("unstorable.vlp")).unwrap();

    for (line, named) in [
        ("LABELS ./labels.json", "LABELS"),
        ("EXPOSE browse", "EXPOSE"),
        ("PATCH ./foreign.vlp", "test/other"),
        ("PATCH ./unstorable.vlp", "L0/F0"),
        ("DELETE (\"France\", \"capital\", \"Paris\")", "France"),
    ] {
        let err = build(root.path(), &format!("FROM ./base.vindex\n{line}\n")).unwrap_err();
        assert!(err.contains(named), "{line}: {err}");
        assert!(!root.path().join("out").exists(), "{line} left an output");
    }
    let err = build_with(root.path(), "FROM ./base.vindex\n", |args| {
        args.compile = Some("gguf".into())
    })
    .unwrap_err();
    assert!(err.contains("COMPILE CURRENT INTO MODEL"), "{err}");
    assert!(err.contains("Nothing yet exports retrieval facts"), "{err}");
    assert!(!root.path().join("out").exists());
}

#[test]
fn a_directory_without_a_vindexfile_is_an_error() {
    let root = tempfile::tempdir().unwrap();
    let err = run(BuildArgs {
        dir: root.path().to_path_buf(),
        stage: None,
        output: None,
        compile: None,
    })
    .unwrap_err();
    assert!(err.to_string().contains("Vindexfile not found"), "{err}");
}
