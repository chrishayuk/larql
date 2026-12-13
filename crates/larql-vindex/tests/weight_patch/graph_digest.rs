//! A patched container says about its graph what the container it was made
//! from says: an edit changes weights, so it neither adds a digest nor drops
//! one.

use larql_vindex::format::vindex3::fixtures::bf16_container_with_q8_pack_without_graph_digest;
use larql_vindex::format::vindex3::inspect::inspect_container;
use larql_vindex::format::vindex3::weight_patch::{apply_weight_patch, WeightEdit, WeightPatch};

use crate::fixture::*;

/// The digest the source records, after checking that its patched copy
/// records the same and reports the same gaps.
fn digest_kept_by_a_patch(src: &Source) -> Option<String> {
    let out = src.out("edited.vindex3");
    let patch = WeightPatch {
        tensor: TENSOR.to_string(),
        edits: vec![WeightEdit {
            row: 5,
            col: 33,
            delta: 0.0625,
        }],
    };
    apply_weight_patch(&src.container, &patch, &out).unwrap();
    assert_ne!(
        tensor_bytes(&out, CANONICAL, TENSOR),
        tensor_bytes(&src.container, CANONICAL, TENSOR)
    );
    let [before, after] = [&src.container, &out].map(|c| inspect_container(c, true).unwrap());
    assert!(after.is_coherent(), "{:?}", after.defects);
    assert_eq!(after.index.uncovered(), before.index.uncovered());
    assert_eq!(
        after.index.system_graph_sha256,
        before.index.system_graph_sha256
    );
    before.index.system_graph_sha256
}

#[test]
fn a_patch_keeps_the_digest_its_source_records() {
    assert!(digest_kept_by_a_patch(&source_with_pack()).is_some());
}

#[test]
fn a_patch_of_a_container_without_a_digest_adds_none() {
    let dir = tempfile::tempdir().unwrap();
    let container = bf16_container_with_q8_pack_without_graph_digest(dir.path());
    assert_eq!(digest_kept_by_a_patch(&Source { dir, container }), None);
}
