//! Results a bounded search must not leave out, and what a merge keeps.

use larql_core::*;

fn chain(graph: &mut Graph, names: &[&str]) {
    for pair in names.windows(2) {
        graph.add_edge(Edge::new(pair[0], "next", pair[1]));
    }
}

/// `X` is two hops away directly and three through the long branch, so what
/// lies past it is inside the limit only by the short one. Either branch may
/// be walked first.
#[test]
fn dfs_reaches_every_node_within_the_depth_limit() {
    let short = ["S", "X", "Y", "Z"];
    let long = ["S", "A", "B", "X"];
    for branches in [[&short[..], &long[..]], [&long[..], &short[..]]] {
        let mut graph = Graph::new();
        for branch in branches {
            chain(&mut graph, branch);
        }
        let found = dfs(&graph, "S", 3);
        let mut nodes = found.nodes.clone();
        nodes.sort();
        assert_eq!(nodes, ["A", "B", "S", "X", "Y", "Z"]);
        assert_eq!(found.depths, bfs_traversal(&graph, "S", 3).depths);
        assert_eq!(found.max_depth, 3);
        // One edge per reached node, along a branch that explains its depth.
        assert_eq!(found.edges.len(), nodes.len() - 1);
        for edge in &found.edges {
            assert_eq!(found.depths[&edge.object], found.depths[&edge.subject] + 1);
        }
    }
}

/// The best path is the last one found, past the point where collection used
/// to stop.
#[test]
fn walk_all_paths_keeps_the_best_path_however_late_it_is_found() {
    const POOR: usize = 50;
    let mut graph = Graph::new();
    for i in 0..POOR {
        graph.add_edge(Edge::new("S", "to", format!("poor{i}")).with_confidence(0.2));
    }
    graph.add_edge(Edge::new("S", "to", "best").with_confidence(0.9));
    let paths = walk_all_paths(&graph, "S", &["to"], 2);
    let found: Vec<_> = paths.iter().map(|p| p.destination.as_str()).collect();
    assert_eq!(found, ["best", "poor0"]);
    assert!(walk_all_paths(&graph, "S", &["to"], 0).is_empty());
}

#[test]
fn search_finds_a_hyphenated_name_by_its_own_spelling() {
    let mut graph = Graph::new();
    graph.add_edge(Edge::new("Jean-Luc", "captain-of", "Enterprise"));
    graph.add_edge(Edge::new("Kirk", "born-in", "Iowa"));
    for query in ["Jean-Luc", "jean luc", "captain-of"] {
        let hits = graph.search(query, 5);
        assert_eq!(hits.len(), 1, "{query}");
        assert_eq!(hits[0].subject, "Jean-Luc");
    }
}

#[test]
fn a_merge_replaces_in_place_and_keeps_the_indexes() {
    let mut target = Graph::new();
    chain(&mut target, &["A", "B", "C"]);
    let mut weak = Edge::new("A", "next", "D").with_confidence(0.1);
    weak.source = SourceType::Unknown;
    target.add_edge(weak);
    let mut other = Graph::new();
    other.add_edge(Edge::new("A", "next", "D").with_confidence(0.8));
    other.add_edge(Edge::new("A", "next", "B").with_confidence(0.3));

    let merged = merge_graphs_with_strategy(&mut target, &other, MergeStrategy::MaxConfidence);
    assert_eq!(merged, 1);
    assert_eq!(target.edge_count(), 3);
    assert_eq!(target.get_edge("A", "next", "D").unwrap().confidence, 0.8);
    assert_eq!(target.get_edge("A", "next", "B").unwrap().confidence, 1.0);
    assert_eq!(target.select_reverse("D", None).len(), 1);
}

/// Two dangling nodes: what they hold is shared by every node, themselves
/// included, and the total stays one.
#[test]
fn pagerank_shares_the_rank_of_dangling_nodes_evenly() {
    let mut graph = Graph::new();
    graph.add_edge(Edge::new("A", "to", "B"));
    graph.add_edge(Edge::new("A", "to", "C"));
    let damping = 0.85;
    let ranks = pagerank(&graph, damping, 1, 0.0).ranks;
    let third = 1.0 / 3.0;
    let base = (1.0 - damping) * third + damping * (2.0 * third) * third;
    assert!((ranks["A"] - base).abs() < 1e-12);
    assert!((ranks["B"] - (base + damping * third / 2.0)).abs() < 1e-12);
    assert!((ranks.values().sum::<f64>() - 1.0).abs() < 1e-12);
}
