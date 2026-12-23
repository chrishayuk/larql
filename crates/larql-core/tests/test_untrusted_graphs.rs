//! Graph files are untrusted: what they state is checked, not assumed.

use larql_core::*;

fn compact(confidence: &str) -> String {
    format!(
        r#"{{"edges":[{{"s":"A","r":"rel","o":"B","c":{confidence}}},{{"s":"B","r":"rel","o":"A","c":{confidence}}}]}}"#
    )
}

fn from_json(text: &str) -> Result<Graph, String> {
    from_bytes(text.as_bytes(), Format::Json).map_err(|e| e.to_string())
}

fn from_csv(text: &str) -> Result<Graph, String> {
    static SERIAL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let serial = SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let name = format!("larql_untrusted_{}_{serial}.csv", std::process::id());
    let path = std::env::temp_dir().join(name);
    std::fs::write(&path, text).unwrap();
    let loaded = load_csv(&path).map_err(|e| e.to_string());
    std::fs::remove_file(&path).unwrap();
    loaded
}

/// A confidence above 1 makes a negative path cost, and a cycle of them had
/// no shortest path: the search never ended.
#[test]
fn a_confidence_outside_the_range_is_refused_on_load() {
    for confidence in ["1.5", "-0.1"] {
        let err = from_json(&compact(confidence)).unwrap_err();
        assert!(err.contains("edge 0") && err.contains(confidence), "{err}");
    }
    assert_eq!(from_json(&compact("1.0")).unwrap().edge_count(), 2);

    let edge = r#"{"subject":"A","relation":"r","object":"B","confidence":2.0}"#;
    assert!(serde_json::from_str::<Edge>(edge).is_err());
}

#[test]
fn a_cycle_of_out_of_range_confidences_does_not_trap_the_search() {
    let mut graph = Graph::new();
    for (from, to) in [("A", "B"), ("B", "A")] {
        let mut edge = Edge::new(from, "rel", to);
        edge.confidence = 1.5;
        graph.add_edge(edge);
    }
    assert!(shortest_path(&graph, "A", "absent").is_none());
    assert_eq!(shortest_path(&graph, "A", "B").unwrap().0, 0.0);
    // A caller's own weights are not traversed when they are negative or NaN.
    for weight in [(|_: &Edge| -1.0) as fn(&Edge) -> f64, |_| f64::NAN] {
        assert!(shortest_path_with_weight(&graph, "A", "B", weight).is_none());
        assert!(!astar(&graph, "A", "B", weight, |_, _| 0.0).found);
    }
}

#[test]
fn json_that_is_not_a_graph_is_refused_rather_than_read_as_empty() {
    for text in [r#"{"nodes":[]}"#, r#"{"edges":{}}"#, "[]"] {
        let err = from_json(text).unwrap_err();
        assert!(err.contains("edges"), "{err}");
    }
    assert_eq!(from_json(r#"{"edges":[]}"#).unwrap().edge_count(), 0);
    let err = from_json(r#"{"edges":[],"metadata":3}"#).unwrap_err();
    assert!(err.contains("metadata"), "{err}");
}

#[test]
fn a_csv_record_that_states_no_edge_is_refused_by_number() {
    let header = "subject,relation,object,confidence,source\n";
    for (record, why) in [
        ("A,rel\n", "object"),
        ("A,rel,B,high\n", "high"),
        ("A,rel,B,1.5\n", "1.5"),
    ] {
        let err = from_csv(&format!("{header}A,rel,C,0.5\n{record}")).unwrap_err();
        assert!(err.contains("record 3") && err.contains(why), "{err}");
    }
    let graph = from_csv(&format!("{header}\nA,rel,B,,manual\nA,rel,C\n")).unwrap();
    assert_eq!(graph.get_edge("A", "rel", "B").unwrap().confidence, 1.0);
    assert_eq!(graph.edge_count(), 2);
}

#[test]
fn csv_quoting_and_line_endings_are_read_or_refused() {
    let graph = from_csv("\"A, \"\"x\"\"\",rel,B\r\nA,rel,C\rA,rel,D").unwrap();
    assert!(graph.exists("A, \"x\"", "rel", "B"));
    assert_eq!(graph.edge_count(), 3);
    for (text, why) in [
        ("A\"x,rel,B\n", "unexpected quote"),
        ("\"A,rel,B\n", "unterminated"),
    ] {
        let err = from_csv(text).unwrap_err();
        assert!(err.contains(why), "{err}");
    }
}
