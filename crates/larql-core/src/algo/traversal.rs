//! BFS and DFS traversal with depth tracking and visit order.

use std::collections::{HashMap, HashSet, VecDeque};

use crate::core::edge::Edge;
use crate::core::graph::Graph;

/// Result of a graph traversal.
#[derive(Debug)]
pub struct TraversalResult {
    /// Entities visited in order.
    pub nodes: Vec<String>,
    /// Edges traversed in order.
    pub edges: Vec<Edge>,
    /// Depth of each visited node from the source.
    pub depths: HashMap<String, usize>,
    /// Maximum depth reached.
    pub max_depth: usize,
}

/// Breadth-first search from a source entity.
pub fn bfs(graph: &Graph, source: &str, max_depth: usize) -> TraversalResult {
    let mut visited: HashSet<String> = HashSet::new();
    let mut discovered: HashSet<String> = HashSet::new();
    let mut queue: VecDeque<(String, usize)> = VecDeque::new();
    let mut nodes = Vec::new();
    let mut edges = Vec::new();
    let mut depths = HashMap::new();
    let mut max_depth_reached = 0;

    queue.push_back((source.to_string(), 0));
    discovered.insert(source.to_string());

    while let Some((node, depth)) = queue.pop_front() {
        if visited.contains(&node) || depth > max_depth {
            continue;
        }
        visited.insert(node.clone());
        nodes.push(node.clone());
        depths.insert(node.clone(), depth);
        if depth > max_depth_reached {
            max_depth_reached = depth;
        }

        for edge in graph.select(&node, None) {
            if depth < max_depth && discovered.insert(edge.object.clone()) {
                edges.push(edge.clone());
                queue.push_back((edge.object.clone(), depth + 1));
            }
        }
    }

    TraversalResult {
        nodes,
        edges,
        depths,
        max_depth: max_depth_reached,
    }
}

/// Depth-first search from a source entity.
///
/// Reaches every entity within `max_depth` hops. An entity first met on a long
/// branch is expanded again when a shorter one reaches it, or whatever lies
/// just past it would be cut off by the longer branch's depth. Its edge and
/// depth then follow the shorter branch; its place in the order does not move.
pub fn dfs(graph: &Graph, source: &str, max_depth: usize) -> TraversalResult {
    let mut stack: Vec<(String, usize, Option<Edge>)> = vec![(source.to_string(), 0, None)];
    let mut nodes = Vec::new();
    let mut edges: Vec<Edge> = Vec::new();
    // Where in `edges` the edge that reached each entity is.
    let mut reached_by: HashMap<String, usize> = HashMap::new();
    let mut depths: HashMap<String, usize> = HashMap::new();

    while let Some((node, depth, via)) = stack.pop() {
        let first_visit = match depths.get(&node) {
            Some(&known) if known <= depth => continue,
            known => known.is_none(),
        };
        depths.insert(node.clone(), depth);
        if first_visit {
            nodes.push(node.clone());
        }
        if let Some(edge) = via {
            match reached_by.get(&node) {
                Some(&at) => edges[at] = edge,
                None => {
                    reached_by.insert(node.clone(), edges.len());
                    edges.push(edge);
                }
            }
        }
        if depth == max_depth {
            continue;
        }
        for edge in graph.select(&node, None) {
            let next = depth + 1;
            if depths.get(&edge.object).is_none_or(|&known| next < known) {
                stack.push((edge.object.clone(), next, Some(edge.clone())));
            }
        }
    }

    let max_depth = depths.values().copied().max().unwrap_or(0);
    TraversalResult {
        nodes,
        edges,
        depths,
        max_depth,
    }
}
