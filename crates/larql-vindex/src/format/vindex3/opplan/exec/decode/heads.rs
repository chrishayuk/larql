//! One softmax layer's attention step, in whichever form the declared
//! plan and the observer ask for at this layer: plain, observed per head
//! (V3-HEAD-OBS-1), with `ctx_h` interventions (V3-INTERVENE-2), or with
//! heads executed as fixed edges (GRAPH-EDGE-1).

use super::super::backend::{AttentionStepCall, AttentionStepOut, PlanBackend};
use super::super::fixed_edge::{EdgeFiring, ResolvedEdge};
use super::super::intervene_heads::{HeadFiring, HeadInterventionPlan};
use super::super::observe::{StepEvent, StepObserver};
use crate::error::VindexError;

/// The step at `(layer, position)`. Firings are appended to `firings`
/// (`ctx_h` interventions, then edges).
///
/// An edged layer is refused when the observer wants per-head records
/// there: an edged head has no distribution to report, and a record that
/// pretended otherwise would be a fabrication.
pub(super) fn attention_step_at<B: PlanBackend + ?Sized>(
    backend: &B,
    step: AttentionStepCall<'_>,
    (layer, position): (usize, usize),
    observer: &mut dyn StepObserver,
    head_interventions: &HeadInterventionPlan,
    history: &[Option<u32>],
    firings: (&mut Vec<HeadFiring>, &mut Vec<EdgeFiring>),
) -> Result<AttentionStepOut, VindexError> {
    let (head_firings, edge_firings) = firings;
    let heads = step.op.num_q_heads;
    let wants_heads = observer.wants_attention_heads_at(layer, position);
    let declared = head_interventions.edges().at_layer(layer);
    // Each edge decides, at this position, between its sources and dense;
    // a dense decision leaves the head to the ordinary aggregation.
    let start = step.op.history().required_start(position);
    let token_at = |q: usize| -> Result<u32, VindexError> {
        history.get(q).copied().flatten().ok_or_else(|| {
            VindexError::Parse(format!(
                "an edge rule at layer {layer} tests the token at position {q}, which was entered \
                 without one"
            ))
        })
    };
    let mut edges: Vec<ResolvedEdge> = Vec::new();
    for edge in &declared {
        match edge.resolve_at(position, start, &token_at)? {
            Some(sources) => edges.push(ResolvedEdge {
                layer,
                head: edge.head,
                sources,
                skip_keys: !edge.keeps_keys(),
            }),
            None => edge_firings.push(EdgeFiring {
                layer,
                head: edge.head,
                position,
                dense_fallback: true,
                sources_read: 0,
                keys_not_scored: 0,
                q_rows_skipped: 0,
                k_rows_skipped: 0,
            }),
        }
    }
    let intervenes = head_interventions.touches_layer(layer);
    let mut fired_heads: Vec<HeadFiring> = Vec::new();
    let mut head_intervene = |head: usize, ctx_h: &mut [f32]| {
        if let Some(intervention) = head_interventions.at(layer, head, position) {
            intervention.apply(ctx_h);
            fired_heads.push(HeadFiring {
                layer,
                head,
                position,
                kind: intervention.kind(),
            });
        }
    };
    if !declared.is_empty() && wants_heads {
        return Err(VindexError::Parse(format!(
            "per-head observation at layer {layer} is not served while a head there is \
             executed as a fixed edge; it has no attention distribution to report"
        )));
    }
    let out = if !edges.is_empty() {
        if wants_heads {
            return Err(VindexError::Parse(format!(
                "per-head observation at layer {layer} is not served while a head there is \
                 executed as a fixed edge; it has no attention distribution to report"
            )));
        }
        let (out, fired) = backend.attention_step_edged(
            step,
            &edges,
            intervenes.then_some(&mut head_intervene as &mut _),
        )?;
        edge_firings.extend(fired);
        out
    } else if intervenes {
        // V3-INTERVENE-2: the tap (if armed) still fires on the
        // uninintervened `ctx_h` first (J3); declaring nothing at this
        // layer costs nothing (J4/JF1).
        if wants_heads {
            backend.attention_step_intervened(
                step,
                Some(&mut |record| observer.attention_head(layer, record)),
                &mut head_intervene,
            )?
        } else {
            backend.attention_step_intervened(step, None, &mut head_intervene)?
        }
    } else if wants_heads {
        // V3-HEAD-OBS-1: the tap fires inside the kernel; the structural
        // event below closes it before the write.
        backend
            .attention_step_observed(step, &mut |record| observer.attention_head(layer, record))?
    } else {
        return backend.attention_step(step);
    };
    if wants_heads {
        observer.event(StepEvent::HeadsObserved { layer, heads });
    }
    for fired in &fired_heads {
        observer.event(StepEvent::HeadIntervened {
            layer: fired.layer,
            head: fired.head,
            kind: fired.kind,
        });
    }
    head_firings.extend(fired_heads);
    Ok(out)
}
