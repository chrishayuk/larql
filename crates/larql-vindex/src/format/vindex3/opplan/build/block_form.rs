//! Closure for the facts a family declares about its block and that the
//! operand estate cannot show.

use std::collections::BTreeMap;

use larql_models::config::{FinalNorm, PositionPolicy, ResidualTopology};

use super::super::super::encode::segment::SegmentTensor;
use super::super::super::graph::component::Component;
use super::super::super::graph::surface::ExecutionSurface;
use super::super::super::graph::{LogicalObject, NormPlacement, ObjectKind};
use super::super::ClosureDefect;

/// Three disagreements, each a defect: a final norm shipped by a stack that
/// declares it has none; a carrier-normed or parallel block under a
/// residual that is not one vector; and ALiBi beside another change to the
/// attention scores. No reference runs either of the last two, so nothing
/// says which of the pair would act first.
pub(super) fn block_form_defects(
    surface: &ExecutionSurface,
    component: &Component,
    placement: NormPlacement,
    tables: &BTreeMap<ObjectKind, (&LogicalObject, Vec<SegmentTensor>)>,
    defects: &mut Vec<ClosureDefect>,
) {
    if surface.norm.final_site == FinalNorm::Absent {
        if let Some((object, tensors)) = tables.get(&ObjectKind::FinalNorm) {
            defects.push(ClosureDefect::ContradictoryDeclaration {
                component: component.id.clone(),
                detail: format!(
                    "the stack declares no final norm and ships {} tensor(s) in `{}`",
                    tensors.len(),
                    object.id
                ),
            });
        }
    }
    let alibi = component
        .attention
        .as_ref()
        .is_some_and(|table| table.iter().any(|l| l.position == PositionPolicy::Alibi));
    let rescored = surface
        .attention
        .as_ref()
        .is_some_and(|a| a.logit_softcapping.is_some() || a.sinks.is_some());
    if alibi && rescored {
        defects.push(ClosureDefect::ContradictoryDeclaration {
            component: component.id.clone(),
            detail: "ALiBi is declared beside a score softcap or attention sinks, and no \
                     reference orders the two"
                .to_string(),
        });
    }
    let one_vector = matches!(surface.residual_topology, ResidualTopology::SingleStream);
    if !one_vector
        && matches!(
            placement,
            NormPlacement::PostResidual | NormPlacement::PreParallel
        )
    {
        defects.push(ClosureDefect::ContradictoryDeclaration {
            component: component.id.clone(),
            detail: format!(
                "{placement:?} blocks are defined on a single residual stream, and this \
                 component declares {:?}",
                surface.residual_topology
            ),
        });
    }
}
