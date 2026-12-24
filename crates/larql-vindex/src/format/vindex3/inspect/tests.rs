//! The generation gate on the inspect path.
//!
//! `inspect_container` is the opening step for every graph-path consumer,
//! so it must refuse by name before reading any other byte: a VINDEX2
//! directory, a schema this build does not read, and an index with no
//! version at all are three different refusals, and none of them may be
//! reported as a parse error in something else.

use super::*;
use crate::format::generation::{V2_CURRENT_SCHEMA, V3_CURRENT_SCHEMA};
use crate::format::vindex3::encode::segment::SegmentTensor;
use crate::format::vindex3::fixtures::{encode_fixture_container, miniature_glimmer};

fn fixture() -> tempfile::TempDir {
    let checkpoint = tempfile::tempdir().unwrap();
    let container = tempfile::tempdir().unwrap();
    encode_fixture_container(
        miniature_glimmer,
        checkpoint.path(),
        container.path(),
        "inspect-fixture",
    );
    container
}

fn rewrite_version(root: &Path, version: Option<u64>) {
    let path = root.join(INDEX_JSON);
    let mut index: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    match version {
        Some(v) => {
            index["version"] = serde_json::json!(v);
        }
        None => {
            index.as_object_mut().unwrap().remove("version");
        }
    }
    std::fs::write(&path, serde_json::to_string_pretty(&index).unwrap()).unwrap();
}

#[test]
fn the_current_schema_inspects() {
    let container = fixture();
    let inspection = inspect_container(container.path(), false).expect("current schema inspects");
    assert!(inspection.defects.is_empty(), "{:?}", inspection.defects);
}

#[test]
fn a_future_schema_is_refused_by_version_before_anything_else_is_read() {
    let container = fixture();
    let future = u64::from(V3_CURRENT_SCHEMA) + 1;
    rewrite_version(container.path(), Some(future));
    let err = inspect_container(container.path(), false).expect_err("a future schema must refuse");
    assert!(
        matches!(&err, VindexError::UnknownContainerGeneration { found, .. } if u64::from(*found) == future),
        "refusal must name the version it found: {err}"
    );
    assert!(err.to_string().contains(&future.to_string()), "{err}");
}

#[test]
fn a_vindex2_index_is_refused_as_the_wrong_generation() {
    let container = fixture();
    rewrite_version(container.path(), Some(u64::from(V2_CURRENT_SCHEMA)));
    let err = inspect_container(container.path(), false).expect_err("a VINDEX2 index must refuse");
    assert!(
        matches!(
            &err,
            VindexError::WrongContainerGeneration {
                found: "VINDEX2",
                required: "VINDEX3"
            }
        ),
        "{err}"
    );
}

#[test]
fn an_index_with_no_version_is_refused_not_assumed_current() {
    let container = fixture();
    rewrite_version(container.path(), None);
    let err = inspect_container(container.path(), false).expect_err("no version, no inspection");
    assert!(
        matches!(
            &err,
            VindexError::UnknownContainerGeneration { found: 0, .. }
        ),
        "{err}"
    );
}

// ── the segment table ────────────────────────────────────────────────

fn tensor(name: &str, offset: u64, len: u64) -> SegmentTensor {
    SegmentTensor {
        name: name.to_string(),
        dtype: "F32".to_string(),
        shape: vec![len as usize / 4],
        offset,
        len,
    }
}

/// Over a payload whose bytes are all different.
fn table_defects(table: &[SegmentTensor], payload_bytes: u64) -> Vec<String> {
    let payload: Vec<u8> = (0..payload_bytes as u8).collect();
    let mut segment = std::io::Cursor::new(payload);
    segment_table::defects(&mut segment, 0, table, payload_bytes).unwrap()
}

/// What an encode with overlapping bindings writes. Containers in use have
/// this, so it must stay readable.
#[test]
fn a_tensor_stored_twice_with_the_same_bytes_is_not_a_defect() {
    let table = [tensor("a", 0, 8), tensor("a", 8, 8)];
    let mut segment = std::io::Cursor::new(vec![7u8; 16]);
    let found = segment_table::defects(&mut segment, 0, &table, 16).unwrap();
    assert_eq!(found, Vec::<String>::new());
}

#[test]
fn a_table_that_describes_its_payload_has_no_defects() {
    // A zero-length tensor shares an offset with its neighbour, and a packed
    // encoding's length is not its shape's to decide.
    let mut packed = tensor("packed", 24, 8);
    packed.dtype = "Q4_K".to_string();
    packed.shape = vec![2, 256];
    let table = [
        tensor("a", 0, 8),
        tensor("empty", 8, 0),
        tensor("b", 8, 16),
        packed,
    ];
    assert_eq!(table_defects(&table, 32), Vec::<String>::new());
}

#[test]
fn each_way_a_table_misdescribes_its_payload_is_named() {
    let mut wrong_length = tensor("short", 0, 8);
    wrong_length.shape = vec![3];
    let cases = [
        (vec![tensor("a", 0, 8), tensor("a", 8, 8)], "listed twice"),
        (vec![tensor("a", 0, 8), tensor("b", 4, 8)], "overlap"),
        (vec![tensor("a", 8, 16)], "ends at byte 24 of a 16-byte"),
        (vec![wrong_length], "elements are 12"),
    ];
    for (table, why) in cases {
        let found = table_defects(&table, 16);
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(found[0].contains(why), "{found:?}");
    }
}

/// Rewrite the header of a segment holding at least two tensors, leaving its
/// payload as it was. Returns the segment's path.
fn edit_a_table(root: &Path, edit: impl FnOnce(&mut [SegmentTensor])) -> std::path::PathBuf {
    let index = inspect_container(root, false).unwrap().index;
    let (path, mut header, start) = index
        .representations
        .values()
        .find_map(|entry| {
            let path = root.join(&entry.segment);
            let (header, start) = read_segment_header(&path).unwrap();
            (header.tensors.len() > 1).then_some((path, header, start))
        })
        .expect("the fixture has a segment of two tensors");
    let bytes = std::fs::read(&path).unwrap();
    edit(&mut header.tensors);
    let json = serde_json::to_vec(&header).unwrap();
    let mut rewritten = (json.len() as u64).to_le_bytes().to_vec();
    rewritten.extend_from_slice(&json);
    rewritten.extend_from_slice(&bytes[start as usize..]);
    std::fs::write(&path, rewritten).unwrap();
    path
}

/// Every reader adds the offset and multiplies the shape, so a table where
/// either wraps is refused where it is read.
#[test]
fn a_table_no_file_can_hold_is_refused_by_the_reader() {
    let edits: [fn(&mut SegmentTensor); 2] = [
        |t| t.offset = u64::MAX,
        |t| t.shape = vec![usize::MAX, 0, 2],
    ];
    for edit in edits {
        let container = fixture();
        let path = edit_a_table(container.path(), |table| edit(&mut table[0]));
        let err = read_segment_header(&path).unwrap_err().to_string();
        assert!(err.contains("which no file can hold"), "{err}");
        assert!(!inspect_container(container.path(), false)
            .unwrap()
            .is_coherent());
    }
}

/// The declared length sizes a buffer, so it is checked against the file
/// before anything is allocated.
#[test]
fn a_tensor_past_the_end_of_its_segment_is_refused_before_it_is_read() {
    use crate::format::vindex3::encode::segment::check_tensor_in_file;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("segment.bin");
    std::fs::write(&path, [0u8; 16]).unwrap();
    let file = std::fs::File::open(&path).unwrap();
    check_tensor_in_file(&file, 8, &tensor("fits", 0, 8)).unwrap();
    let err = check_tensor_in_file(&file, 8, &tensor("cut", 4, 8))
        .unwrap_err()
        .to_string();
    assert!(err.contains("which was cut short"), "{err}");
}

/// Every hash still matches: the header is not under the payload digest.
#[test]
fn a_container_whose_table_repeats_a_tensor_is_a_defect() {
    let container = fixture();
    edit_a_table(container.path(), |table| {
        table[1].name = table[0].name.clone();
    });

    let defects = inspect_container(container.path(), true).unwrap().defects;
    assert!(
        defects
            .iter()
            .any(|d| format!("{d:?}").contains("listed twice")),
        "{defects:?}"
    );
}

#[test]
fn a_table_the_index_names_and_nothing_reads_is_a_defect() {
    for field in ["auxiliary_references", "representation_attestations"] {
        let container = fixture();
        let path = container.path().join(INDEX_JSON);
        let mut index: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        index[field] = "table.json".into();
        std::fs::write(&path, index.to_string()).unwrap();
        for damage in [None, Some("{")] {
            if let Some(text) = damage {
                std::fs::write(container.path().join("table.json"), text).unwrap();
            }
            let inspection = inspect_container(container.path(), false).unwrap();
            assert!(!inspection.is_coherent(), "{field} {damage:?}");
        }
    }
}
