use super::*;
use crate::core::enums::SourceType;
use crate::core::schema::RelationMeta;

/// Where the first edge record keeps its source tag and metadata length, and
/// where the metadata section of a one-edge file starts.
const SOURCE_FIELD: usize = HEADER_SIZE + TRIPLE_SIZE + 8;
const META_LEN_FIELD: std::ops::Range<usize> = SOURCE_FIELD + 8..SOURCE_FIELD + 12;
const ONE_EDGE_META_SECTION: usize = SOURCE_FIELD + RECORD_TAIL_SIZE;

#[test]
fn the_graph_schema_and_metadata_survive_a_round_trip() {
    let mut graph = Graph::new();
    graph.metadata.insert("model".into(), "test/model".into());
    graph.schema.add(RelationMeta {
        name: "capital-of".into(),
        subject_types: vec!["city".into()],
        object_types: Vec::new(),
        reversible: false,
        reverse_name: None,
    });
    let loaded = from_packed_bytes(&to_packed_bytes(&graph).unwrap()).unwrap();
    assert_eq!(loaded.metadata, graph.metadata);
    let relation = loaded.schema.get("capital-of").unwrap();
    assert_eq!(relation.subject_types, ["city"]);
    assert!(!relation.reversible);
}

/// A version 1 file: one edge with an f32 confidence and an injection.
fn version_1_file(confidence: f32) -> Vec<u8> {
    let mut injection = 7u32.to_le_bytes().to_vec();
    injection.extend(0.5f32.to_le_bytes());
    let record_size = ScoreWidth::F32.record_size();
    let mut bytes = MAGIC.to_vec();
    bytes.extend(FORMAT_VERSION_F32.to_le_bytes());
    bytes.extend([0u8; 2]);
    bytes.extend(1u64.to_le_bytes());
    bytes.extend(3u64.to_le_bytes());
    bytes.extend(((HEADER_SIZE + record_size + injection.len()) as u64).to_le_bytes());
    for index in 0u32..3 {
        bytes.extend(index.to_le_bytes());
    }
    bytes.extend(confidence.to_le_bytes());
    bytes.extend([SOURCE_MANUAL, 0, 1, 0]);
    bytes.extend(0u32.to_le_bytes());
    bytes.extend((injection.len() as u32).to_le_bytes());
    bytes.extend(injection);
    for text in ["A", "rel", "B"] {
        bytes.extend((text.len() as u32).to_le_bytes());
        bytes.extend(text.as_bytes());
    }
    bytes
}

#[test]
fn version_1_files_are_still_read() {
    let graph = from_packed_bytes(&version_1_file(0.25)).unwrap();
    let edge = graph.get_edge("A", "rel", "B").unwrap();
    assert_eq!(edge.confidence, 0.25);
    assert_eq!(edge.source, SourceType::Manual);
    assert_eq!(edge.injection, Some((7, 0.5)));
}

#[test]
fn a_confidence_outside_the_range_is_refused() {
    for confidence in [1.5, -0.5, f32::NAN] {
        let err = from_packed_bytes(&version_1_file(confidence)).unwrap_err();
        assert!(err.to_string().contains("confidence"), "{err}");
    }
}

#[test]
fn an_unknown_version_and_damaged_attributes_are_refused() {
    let mut graph = Graph::new();
    graph.metadata.insert("model".into(), "test/model".into());
    let bytes = to_packed_bytes(&graph).unwrap();
    let mut unknown = bytes.clone();
    unknown[4..6].copy_from_slice(&(FORMAT_VERSION + 1).to_le_bytes());
    assert!(from_packed_bytes(&unknown).is_err());

    let mut too_long = bytes.clone();
    too_long[HEADER_SIZE..HEADER_SIZE + ATTRIBUTES_LEN_SIZE]
        .copy_from_slice(&u32::MAX.to_le_bytes());
    let mut not_json = bytes;
    not_json[HEADER_SIZE + ATTRIBUTES_LEN_SIZE] = b'!';
    for damaged in [too_long, not_json] {
        let err = from_packed_bytes(&damaged).unwrap_err();
        assert!(err.to_string().contains("graph attributes"), "{err}");
    }
}

#[test]
fn test_roundtrip_basic() {
    let mut graph = Graph::new();
    graph.add_edge(Edge::new("France", "capital-of", "Paris").with_confidence(0.9));
    graph.add_edge(
        Edge::new("Germany", "capital-of", "Berlin")
            .with_confidence(0.85)
            .with_source(SourceType::Parametric),
    );
    graph.add_edge(Edge::new("Japan", "capital-of", "Tokyo").with_confidence(0.95));

    let bytes = to_packed_bytes(&graph).unwrap();
    let loaded = from_packed_bytes(&bytes).unwrap();

    assert_eq!(loaded.edge_count(), 3);
    assert!(loaded.exists("France", "capital-of", "Paris"));
    assert!(loaded.exists("Germany", "capital-of", "Berlin"));
    assert!(loaded.exists("Japan", "capital-of", "Tokyo"));
}

#[test]
fn test_roundtrip_with_metadata() {
    let mut graph = Graph::new();
    graph.add_edge(
        Edge::new("France", "capital-of", "Paris")
            .with_confidence(0.9)
            .with_metadata("layer", serde_json::json!(26))
            .with_metadata("feature", serde_json::json!(9515)),
    );

    let bytes = to_packed_bytes(&graph).unwrap();
    let loaded = from_packed_bytes(&bytes).unwrap();

    assert_eq!(loaded.edge_count(), 1);
    let edge = &loaded.edges()[0];
    let meta = edge.metadata.as_ref().unwrap();
    assert_eq!(meta.get("layer").unwrap(), &serde_json::json!(26));
    assert_eq!(meta.get("feature").unwrap(), &serde_json::json!(9515));
}

#[test]
fn test_roundtrip_with_injection() {
    let mut graph = Graph::new();
    let mut edge = Edge::new("A", "rel", "B").with_confidence(0.5);
    edge.injection = Some((10, 0.75));
    graph.add_edge(edge);

    let bytes = to_packed_bytes(&graph).unwrap();
    let loaded = from_packed_bytes(&bytes).unwrap();

    assert_eq!(loaded.edge_count(), 1);
    let loaded_edge = &loaded.edges()[0];
    let (layer, score) = loaded_edge.injection.unwrap();
    assert_eq!(layer, 10);
    assert!((score - 0.75).abs() < 0.01);
}

#[test]
fn test_roundtrip_with_metadata_and_injection() {
    let mut graph = Graph::new();
    let mut edge = Edge::new("X", "rel", "Y")
        .with_confidence(0.8)
        .with_metadata("key", serde_json::json!("value"));
    edge.injection = Some((5, 0.5));
    graph.add_edge(edge);

    let bytes = to_packed_bytes(&graph).unwrap();
    let loaded = from_packed_bytes(&bytes).unwrap();

    assert_eq!(loaded.edge_count(), 1);
    let e = &loaded.edges()[0];
    assert!(e.metadata.is_some());
    assert_eq!(
        e.metadata.as_ref().unwrap().get("key").unwrap(),
        &serde_json::json!("value")
    );
    let (layer, score) = e.injection.unwrap();
    assert_eq!(layer, 5);
    assert!((score - 0.5).abs() < 0.01);
}

#[test]
fn test_roundtrip_empty_graph() {
    let graph = Graph::new();
    let bytes = to_packed_bytes(&graph).unwrap();
    let loaded = from_packed_bytes(&bytes).unwrap();
    assert_eq!(loaded.edge_count(), 0);
}

#[test]
fn test_roundtrip_source_types() {
    let mut graph = Graph::new();
    graph.add_edge(Edge::new("A", "r", "B").with_source(SourceType::Parametric));
    graph.add_edge(Edge::new("C", "r", "D").with_source(SourceType::Document));
    graph.add_edge(Edge::new("E", "r", "F").with_source(SourceType::Wikidata));
    graph.add_edge(Edge::new("G", "r", "H").with_source(SourceType::Manual));
    graph.add_edge(Edge::new("I", "r", "J").with_source(SourceType::Installed));
    graph.add_edge(Edge::new("K", "r", "L").with_source(SourceType::Unknown));

    let bytes = to_packed_bytes(&graph).unwrap();
    let loaded = from_packed_bytes(&bytes).unwrap();

    assert_eq!(loaded.edge_count(), 6);
    // Check that sources roundtrip
    let sources: Vec<_> = loaded.edges().iter().map(|e| e.source.clone()).collect();
    assert!(sources.contains(&SourceType::Parametric));
    assert!(sources.contains(&SourceType::Document));
    assert!(sources.contains(&SourceType::Wikidata));
    assert!(sources.contains(&SourceType::Manual));
    assert!(sources.contains(&SourceType::Installed));
    assert!(sources.contains(&SourceType::Unknown));
}

#[test]
fn test_string_interning() {
    let mut graph = Graph::new();
    // "capital-of" appears 3 times but should be interned once
    graph.add_edge(Edge::new("France", "capital-of", "Paris"));
    graph.add_edge(Edge::new("Germany", "capital-of", "Berlin"));
    graph.add_edge(Edge::new("Japan", "capital-of", "Tokyo"));

    let bytes = to_packed_bytes(&graph).unwrap();
    // Should be much smaller than JSON
    let json_bytes = serde_json::to_vec(&graph.to_json_value()).unwrap();
    assert!(bytes.len() < json_bytes.len());
}

#[test]
fn test_confidence_precision() {
    let mut graph = Graph::new();
    graph.add_edge(Edge::new("A", "rel", "B").with_confidence(0.123456789));

    let bytes = to_packed_bytes(&graph).unwrap();
    let loaded = from_packed_bytes(&bytes).unwrap();

    assert_eq!(loaded.edges()[0].confidence, 0.123456789);
    assert!(crate::diff(&graph, &loaded).changed.is_empty());
}

#[test]
fn test_invalid_magic() {
    let bytes = vec![0u8; 40];
    let result = from_packed_bytes(&bytes);
    assert!(result.is_err());
}

#[test]
fn test_invalid_string_table_offset_returns_error() {
    let graph = Graph::new();
    let mut bytes = to_packed_bytes(&graph).unwrap();
    let bad_offset = (bytes.len() as u64 + 1).to_le_bytes();
    bytes[24..32].copy_from_slice(&bad_offset);

    let result = from_packed_bytes(&bytes);
    assert!(result.is_err());
}

#[test]
fn test_truncated_edge_section_returns_error() {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&MAGIC);
    bytes.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    bytes.extend_from_slice(&[0u8; 2]);
    bytes.extend_from_slice(&1u64.to_le_bytes());
    bytes.extend_from_slice(&0u64.to_le_bytes());
    bytes.extend_from_slice(&(HEADER_SIZE as u64).to_le_bytes());

    let result = from_packed_bytes(&bytes);
    assert!(result.is_err());
}

#[test]
fn test_out_of_range_string_index_returns_error() {
    let mut graph = Graph::new();
    graph.add_edge(Edge::new("A", "rel", "B"));
    let mut bytes = to_packed_bytes(&graph).unwrap();
    bytes[32..36].copy_from_slice(&99u32.to_le_bytes());

    let result = from_packed_bytes(&bytes);
    assert!(result.is_err());
}

#[test]
fn test_invalid_metadata_range_returns_error() {
    let mut graph = Graph::new();
    graph.add_edge(Edge::new("A", "rel", "B").with_metadata("key", serde_json::json!("v")));
    let mut bytes = to_packed_bytes(&graph).unwrap();
    bytes[META_LEN_FIELD].copy_from_slice(&u32::MAX.to_le_bytes());

    let result = from_packed_bytes(&bytes);
    assert!(result.is_err());
}

#[test]
fn test_invalid_source_tag_returns_error() {
    let mut graph = Graph::new();
    graph.add_edge(Edge::new("A", "rel", "B"));
    let mut bytes = to_packed_bytes(&graph).unwrap();
    bytes[SOURCE_FIELD] = u8::MAX;

    let result = from_packed_bytes(&bytes);
    assert!(result.is_err());
}

#[test]
fn test_invalid_metadata_json_returns_error() {
    let mut graph = Graph::new();
    graph.add_edge(Edge::new("A", "rel", "B").with_metadata("key", serde_json::json!("v")));
    let mut bytes = to_packed_bytes(&graph).unwrap();
    let at = ONE_EDGE_META_SECTION + graph_attributes(&graph).unwrap().len();
    bytes[at] = b'!';

    let result = from_packed_bytes(&bytes);
    assert!(result.is_err());
}

#[test]
fn test_short_injection_payload_returns_error() {
    let mut graph = Graph::new();
    let mut edge = Edge::new("A", "rel", "B");
    edge.injection = Some((1, 0.5));
    graph.add_edge(edge);
    let mut bytes = to_packed_bytes(&graph).unwrap();
    bytes[META_LEN_FIELD].copy_from_slice(&4u32.to_le_bytes());

    let result = from_packed_bytes(&bytes);
    assert!(result.is_err());
}

#[test]
fn test_unsupported_flags_return_error() {
    let graph = Graph::new();
    let mut bytes = to_packed_bytes(&graph).unwrap();
    bytes[6..8].copy_from_slice(&1u16.to_le_bytes());

    let result = from_packed_bytes(&bytes);
    assert!(result.is_err());
}

#[test]
fn test_file_roundtrip() {
    let mut graph = Graph::new();
    graph.add_edge(Edge::new("A", "rel", "B").with_confidence(0.9));

    let dir = std::env::temp_dir().join("larql_packed_test");
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join("test.larql.pak");

    save_packed(&graph, &path).unwrap();
    let loaded = load_packed(&path).unwrap();

    assert_eq!(loaded.edge_count(), 1);
    assert!(loaded.exists("A", "rel", "B"));

    let _ = std::fs::remove_dir_all(&dir);
}

/// One damaged field per refusal, each named by its message.
#[test]
fn every_damaged_field_is_refused_by_name() {
    const EDGE_COUNT: usize = 8;
    const STRING_COUNT: usize = 16;
    const RELATION: usize = HEADER_SIZE + 4;
    const OBJECT: usize = HEADER_SIZE + 8;
    const HAS_METADATA: usize = SOURCE_FIELD + 1;
    let plain = Edge::new("A", "rel", "B");
    let mut full = plain.clone().with_metadata("key", serde_json::json!("v"));
    full.injection = Some((1, 0.5));
    let injection_only = (ScoreWidth::F64.injection_size() as u32).to_le_bytes();

    let cases: [(&Edge, usize, &[u8], &str); 9] = [
        (&plain, RELATION, &[99], "relation string index"),
        (&plain, OBJECT, &[99], "object string index"),
        (
            &plain,
            EDGE_COUNT,
            &[u8::MAX; 8],
            "edge section size overflow",
        ),
        (&plain, STRING_COUNT, &[4], "string table"),
        (&plain, META_LEN_FIELD.start, &[1], "without metadata flags"),
        (&plain, HAS_METADATA, &[1], "flags set without payload"),
        (
            &full,
            META_LEN_FIELD.start,
            &injection_only,
            "empty metadata JSON",
        ),
        (&full, HAS_METADATA, &[0], "without metadata flag"),
        (&plain, 0, b"X", "magic"),
    ];
    for (edge, at, damage, why) in cases {
        let mut graph = Graph::new();
        graph.add_edge(edge.clone());
        let mut bytes = to_packed_bytes(&graph).unwrap();
        from_packed_bytes(&bytes).unwrap();
        bytes[at..at + damage.len()].copy_from_slice(damage);
        let err = from_packed_bytes(&bytes).unwrap_err().to_string();
        assert!(err.contains(why), "{why}: {err}");
    }
    assert!(from_packed_bytes(&MAGIC).is_err());
}

#[test]
fn a_string_table_entry_that_is_not_text_is_refused() {
    let mut graph = Graph::new();
    graph.add_edge(Edge::new("A", "rel", "B"));
    let mut bytes = to_packed_bytes(&graph).unwrap();
    *bytes.last_mut().unwrap() = u8::MAX;
    let err = from_packed_bytes(&bytes).unwrap_err().to_string();
    assert!(err.contains("UTF-8"), "{err}");
}

#[test]
fn an_injection_layer_the_format_cannot_hold_is_refused() {
    let mut edge = Edge::new("A", "rel", "B");
    edge.injection = Some((u32::MAX as usize + 1, 0.5));
    let mut graph = Graph::new();
    graph.add_edge(edge);
    let err = to_packed_bytes(&graph).unwrap_err().to_string();
    assert!(err.contains("injection layer"), "{err}");
}
