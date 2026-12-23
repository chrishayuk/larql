//! Multi-hop walk strategies.
//!
//! `Graph::walk()` follows a sequence of relations, picking the highest-confidence
//! edge at each hop. This module provides alternative strategies.

use crate::core::edge::Edge;
use crate::core::graph::Graph;

/// Walk result with full path info.
pub struct WalkResult {
    pub destination: String,
    pub path: Vec<Edge>,
    pub min_confidence: f64,
}

/// Walk following relations, collecting the `max_paths` best paths rather than
/// only the highest-confidence edge at each hop.
///
/// Returns paths sorted by minimum confidence along the path (best first),
/// equals in the order they were found. A branch is abandoned only once it
/// cannot beat the paths already kept, so no better path is ever omitted.
pub fn walk_all_paths(
    graph: &Graph,
    subject: &str,
    relations: &[&str],
    max_paths: usize,
) -> Vec<WalkResult> {
    let mut best = Vec::new();
    if max_paths > 0 {
        walk_recursive(
            graph,
            subject,
            relations,
            &mut Vec::new(),
            f64::INFINITY,
            &mut best,
            max_paths,
        );
    }
    best
}

/// Extend `path`, whose weakest edge is `min_confidence`, by the remaining
/// `relations`, keeping `best` sorted and at most `max_paths` long.
fn walk_recursive(
    graph: &Graph,
    current: &str,
    relations: &[&str],
    path: &mut Vec<Edge>,
    min_confidence: f64,
    best: &mut Vec<WalkResult>,
    max_paths: usize,
) {
    let worst_kept = best.last().map(|r| r.min_confidence);
    if best.len() == max_paths && worst_kept.is_some_and(|worst| min_confidence <= worst) {
        return;
    }
    let Some((relation, rest)) = relations.split_first() else {
        let min_confidence = if path.is_empty() { 0.0 } else { min_confidence };
        let at = best.partition_point(|r| r.min_confidence >= min_confidence);
        best.insert(
            at,
            WalkResult {
                destination: current.to_string(),
                path: path.clone(),
                min_confidence,
            },
        );
        best.truncate(max_paths);
        return;
    };
    for edge in graph.select(current, Some(relation)) {
        path.push(edge.clone());
        walk_recursive(
            graph,
            &edge.object,
            rest,
            path,
            min_confidence.min(edge.confidence),
            best,
            max_paths,
        );
        path.pop();
    }
}
