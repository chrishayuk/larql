//! Closure for the facts a family declares about its block and that the
//! operand estate cannot show.

use std::collections::BTreeMap;

use larql_models::config::{FinalNorm, ResidualTopology};

use super::super::super::encode::segment::SegmentTensor;
use super::super::super::graph::component::Component;
use super::super::super::graph::surface::ExecutionSurface;
use super::super::super::graph::{LogicalObject, NormPlacement, ObjectKind};
use super::super::ClosureDefect;

/// Two disagreements, each a defect: a final norm shipped by a stack that
/// declares it has none, and a carrier-normed or parallel block under a
/// residual that is not one vector (no reference runs that combination).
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
