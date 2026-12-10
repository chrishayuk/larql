//! GRAPH-EDGE-1 on the production backend: one decode step with some
//! heads executed as fixed edges ([`super::super::fixed_edge`]).
//!
//! What the edged heads do NOT execute, and the code that guarantees it:
//! their rows of the query projection are never computed (the projection
//! runs over the other heads' contiguous row ranges only), their key rows
//! likewise when every query head reading their KV head is edged, and
//! [`aggregate_heads_edged`] neither reads a key nor scores for them. The
//! skipped rows are zero in the step's Q and in the K row the cache keeps
//! — written, not computed, and read by no head, since only edged heads
//! read a wholly edged KV head. Their V rows and the layer's `o_proj` run
//! as in the dense step.

use std::collections::BTreeSet;

use super::super::backend::{AttentionStepCall, AttentionStepOut, WeightSlice};
use super::super::cpu::physical::{project_matrix, project_rows};
use super::super::fixed_edge::{EdgeFiring, ResolvedEdge};
use super::helpers::{aggregate_heads_edged, source_start};
use crate::error::VindexError;

#[allow(unused_imports)]
use super::*;

impl ProductionBackend {
    pub(super) fn attention_step_edged_impl(
        step: AttentionStepCall<'_>,
        edges: &[ResolvedEdge],
        head_intervene: Option<&mut super::super::backend::HeadIntervene<'_>>,
    ) -> Result<(AttentionStepOut, Vec<EdgeFiring>), VindexError> {
        let call = &step.op;
        let position = step.position;
        let pre = &call.inputs[0];
        let head_dim = call.head_dim;
        let group = call.num_q_heads / call.num_kv_heads;
        if call.gate.as_ref().is_some_and(|g| {
            matches!(
                g.spec.source,
                larql_models::config::GateSource::FusedQueryProjection
            )
        }) || call.sinks.is_some()
        {
            // Admission refuses both; reaching here means a caller skipped it.
            return Err(VindexError::Parse(
                "a fixed edge reached a layer with a fused query gate or sinks, which admission \
                 refuses"
                    .to_string(),
            ));
        }
        let q_skip: BTreeSet<usize> = edges.iter().map(|e| e.head).collect();
        let key_free: BTreeSet<usize> = edges
            .iter()
            .filter(|e| e.skip_keys)
            .map(|e| e.head)
            .collect();
        let kv_skip: BTreeSet<usize> = (0..call.num_kv_heads)
            .filter(|kv| (kv * group..(kv + 1) * group).all(|q| key_free.contains(&q)))
            .collect();

        let mut q = project_skipping(
            &call.w_q,
            pre,
            call.num_q_heads,
            head_dim,
            call.hidden,
            &q_skip,
        )?;
        let mut k = project_skipping(
            &call.w_k,
            pre,
            call.num_kv_heads,
            head_dim,
            call.hidden,
            &kv_skip,
        )?;
        let mut v = project_matrix(&call.w_v, pre, call.num_kv_heads * head_dim, call.hidden)?;
        add_projection_biases(call, &mut q, &mut k, &mut v);
        // The bias landed on rows nothing computed: put them back to zero so
        // the cache holds no half-made key.
        zero_heads(&mut q, &q_skip, head_dim);
        zero_heads(&mut k, &kv_skip, head_dim);
        condition_v_in_place(call, &mut v);
        condition_qk_in_place_keeping(call, position, &mut q, &mut k, None)?;

        let start = source_start(call, position);
        let resolved: Vec<(usize, Vec<(usize, f32)>)> =
            edges.iter().map(|e| (e.head, e.sources.clone())).collect();
        let key_of = |p: usize| {
            if p == position {
                k.as_slice()
            } else {
                step.rows().key(p)
            }
        };
        let value_of = |p: usize| {
            if p == position {
                v.as_slice()
            } else {
                step.rows().value(p)
            }
        };
        let concat = aggregate_heads_edged(call, position, &q, key_of, value_of, &resolved);
        let output = Self::finish_attention(
            call,
            position,
            &q,
            &key_of,
            &value_of,
            concat,
            &[],
            pre,
            None,
            None,
            head_intervene,
        )?;
        let firings = edges
            .iter()
            .zip(&resolved)
            .map(|(edge, (head, sources))| EdgeFiring {
                layer: edge.layer,
                head: *head,
                position,
                dense_fallback: false,
                sources_read: sources.len(),
                keys_not_scored: position + 1 - start,
                q_rows_skipped: head_dim,
                k_rows_skipped: if kv_skip.contains(&(head / group)) {
                    head_dim
                } else {
                    0
                },
            })
            .collect();
        Ok((
            AttentionStepOut {
                key: k,
                value: v,
                output,
            },
            firings,
        ))
    }
}

/// A `[heads · head_dim, in_dim]` projection computed only for the heads
/// not in `skip`, one contiguous row range at a time; skipped heads' rows
/// are zero and were never multiplied.
fn project_skipping(
    weight: &WeightSlice<'_>,
    x: &[f32],
    heads: usize,
    head_dim: usize,
    in_dim: usize,
    skip: &BTreeSet<usize>,
) -> Result<Vec<f32>, VindexError> {
    if skip.is_empty() {
        return project_matrix(weight, x, heads * head_dim, in_dim);
    }
    let rows = weight.rows(heads * head_dim, in_dim)?;
    let mut out = vec![0.0f32; heads * head_dim];
    let mut head = 0;
    while head < heads {
        if skip.contains(&head) {
            head += 1;
            continue;
        }
        let first = head;
        while head < heads && !skip.contains(&head) {
            head += 1;
        }
        let (start, count) = (first * head_dim, (head - first) * head_dim);
        let part = project_rows(rows.slice_rows(in_dim, start, count), x, count)?;
        out[start..start + count].copy_from_slice(&part);
    }
    Ok(out)
}

fn zero_heads(rows: &mut [f32], heads: &BTreeSet<usize>, head_dim: usize) {
    for &h in heads {
        rows[h * head_dim..(h + 1) * head_dim].fill(0.0);
    }
}
