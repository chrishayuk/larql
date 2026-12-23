//! Graph merging with conflict resolution strategies.

use crate::core::enums::MergeStrategy;
use crate::core::enums::SourceType;
use crate::core::graph::Graph;

/// Merge edges from `other` into `target` using the given strategy.
/// Returns count of edges added or updated.
pub fn merge_graphs(target: &mut Graph, other: &Graph) -> usize {
    merge_graphs_with_strategy(target, other, MergeStrategy::Union)
}

/// Merge with explicit strategy.
pub fn merge_graphs_with_strategy(
    target: &mut Graph,
    other: &Graph,
    strategy: MergeStrategy,
) -> usize {
    merge_graphs_with_options(target, other, strategy, default_source_priority)
}

/// Merge with explicit source-priority policy.
pub fn merge_graphs_with_source_priority(
    target: &mut Graph,
    other: &Graph,
    source_priority: impl Fn(&SourceType) -> u8,
) -> usize {
    merge_graphs_with_options(
        target,
        other,
        MergeStrategy::SourcePriority,
        source_priority,
    )
}

fn merge_graphs_with_options(
    target: &mut Graph,
    other: &Graph,
    strategy: MergeStrategy,
    source_priority: impl Fn(&SourceType) -> u8,
) -> usize {
    let mut count = 0;

    for edge in other.edges() {
        let replaces = match target.get_edge(&edge.subject, &edge.relation, &edge.object) {
            None => true,
            Some(old) => match strategy {
                MergeStrategy::Union => false,
                MergeStrategy::MaxConfidence => edge.confidence > old.confidence,
                MergeStrategy::SourcePriority => {
                    source_priority(&edge.source) > source_priority(&old.source)
                }
            },
        };
        if replaces {
            // In place: removing and re-adding rebuilt every index per edge.
            target.insert_edge(edge.clone());
            count += 1;
        }
    }

    count
}

/// Default source priority ordering used by `MergeStrategy::SourcePriority`.
///
/// Higher values are preferred. Call `merge_graphs_with_source_priority` to
/// supply a domain-specific ordering.
pub fn default_source_priority(source: &SourceType) -> u8 {
    match source {
        SourceType::Manual => 5,
        SourceType::Wikidata => 4,
        SourceType::Parametric => 3,
        SourceType::Document => 2,
        SourceType::Installed => 1,
        SourceType::Unknown => 0,
    }
}
