//! A graph that declares one block and ships or carries another does not
//! close. The encoder never writes these; a hand-edited container can.

use super::common::{named, COMPONENT};
use crate::format::vindex3::encode::encode_system;
use crate::format::vindex3::fixtures_gpt_neox::miniature_gpt_neox;
use crate::format::vindex3::fixtures_openai_gpt::miniature_openai_gpt;
use crate::format::vindex3::graph::ExecutionSurface;
use crate::format::vindex3::inspect::inspect_container;
use crate::format::vindex3::opplan::{plan_component_ops, ClosureDefect};
use larql_models::config::{FinalNorm, ResidualTopology};

/// Encode a miniature, rewrite its declared surface, and return every
/// contradiction the plan reports.
fn contradictions<M>(
    write: impl FnOnce(&std::path::Path) -> M,
    rewrite: impl FnOnce(&mut ExecutionSurface),
) -> Vec<String> {
    let checkpoint = tempfile::tempdir().unwrap();
    write(checkpoint.path());
    let container = tempfile::tempdir().unwrap();
    encode_system(&named(checkpoint.path()), container.path()).unwrap();
    let mut inspection = inspect_container(container.path(), false).unwrap();
    let component = inspection
        .graph
        .components
        .iter_mut()
        .find(|component| component.id == COMPONENT)
        .unwrap();
    rewrite(component.execution.as_mut().unwrap());
    let outcome = plan_component_ops(&inspection, container.path(), COMPONENT).unwrap();
    assert!(outcome.plan.is_none() || !outcome.closed());
    outcome
        .defects
        .into_iter()
        .filter_map(|defect| match defect {
            ClosureDefect::ContradictoryDeclaration { component, detail } => {
                assert_eq!(component, COMPONENT);
                Some(detail)
            }
            _ => None,
        })
        .collect()
}

#[test]
fn a_shipped_final_norm_the_stack_says_it_lacks_is_a_defect() {
    let found = contradictions(miniature_gpt_neox, |surface| {
        surface.norm.final_site = FinalNorm::Absent;
    });
    assert!(
        found
            .iter()
            .any(|detail| detail.contains("declares no final norm and ships 2 tensor(s)")),
        "{found:?}"
    );
}

#[test]
fn neither_block_form_runs_on_a_residual_that_is_not_one_vector() {
    let snapshots = |surface: &mut ExecutionSurface| {
        surface.residual_topology = ResidualTopology::AttentionResidual { block_size: 1 };
    };
    for (found, form) in [
        (
            contradictions(miniature_openai_gpt, snapshots),
            "PostResidual",
        ),
        (contradictions(miniature_gpt_neox, snapshots), "PreParallel"),
    ] {
        assert!(
            found.iter().any(|detail| detail.contains(form)
                && detail.contains("defined on a single residual stream")),
            "{form}: {found:?}"
        );
    }
}
