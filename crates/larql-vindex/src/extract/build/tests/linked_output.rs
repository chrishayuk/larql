//! Extracting over hard-linked names leaves the vindex they came from alone.

use super::*;
use crate::format::weights::{write_model_weights_with_opts, WriteWeightsOptions};
use std::collections::BTreeMap;
use std::path::Path;

/// Factor that makes the second model's gate differ from the first's.
const OTHER_MODEL_SCALE: f32 = 3.0;

fn extract_all(weights: &larql_models::ModelWeights, dir: &Path) {
    let mut cb = SilentBuildCallbacks;
    build_vindex(
        weights,
        &tokenizer(),
        "test/linked",
        dir,
        3,
        ExtractLevel::All,
        StorageDtype::F32,
        &mut cb,
    )
    .unwrap();
    let opts = WriteWeightsOptions {
        level: ExtractLevel::All,
        ..Default::default()
    };
    write_model_weights_with_opts(weights, dir, &mut cb, opts).unwrap();
}

fn bytes_of(dir: &Path) -> BTreeMap<String, Vec<u8>> {
    std::fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap())
        .filter(|entry| entry.path().is_file())
        .map(|entry| {
            let name = entry.file_name().into_string().unwrap();
            (name, std::fs::read(entry.path()).unwrap())
        })
        .collect()
}

#[test]
fn extracting_over_hard_links_does_not_change_their_source() {
    let root = TempDir::new().unwrap();
    let (base, out) = (root.path().join("base"), root.path().join("out"));
    std::fs::create_dir(&out).unwrap();
    extract_all(&make_weights(), &base);
    let before = bytes_of(&base);
    assert!(before.len() > 6, "{:?}", before.keys());
    // What a COMPILE or a quantiser leaves: second names for the same files.
    for name in before.keys() {
        std::fs::hard_link(base.join(name), out.join(name)).unwrap();
    }

    let mut other = make_weights();
    for tensor in other.tensors.values_mut() {
        *tensor = (tensor.to_owned() * OTHER_MODEL_SCALE).into_shared();
    }
    extract_all(&other, &out);

    assert_ne!(
        bytes_of(&out)["gate_vectors.bin"],
        before["gate_vectors.bin"]
    );
    for (name, bytes) in bytes_of(&base) {
        assert!(
            before[&name] == bytes,
            "{name} of the source was overwritten"
        );
    }
}
