//! Readers a run applies after its steps, through the session's own prepared image: the logit lens at one
//! position (`LENS`, V3-LENS-1's head pass) and each query head's share of an attention write
//! (`COMPARE RESIDUAL … SITES (attention.head_write)`, V3-HEAD-OBS-1's head-sum decomposition). Both are the
//! readers `vindex3 observe --lens-tokens` / `--heads` run; here they read what the steps recorded rather than
//! riding the steps, so that the session they borrow is no longer stepping.

use std::collections::{BTreeMap, BTreeSet};

use larql_vindex::format::vindex3::opplan::exec::backend::PlanBackend;
use larql_vindex::format::vindex3::opplan::exec::observe::{
    AttentionHeadRecord, CarrierWriteRecord, SublayerSite,
};
use larql_vindex::format::vindex3::opplan::exec::observe_heads::{
    HeadReader, HeadStats, HeadWrite,
};
use larql_vindex::format::vindex3::opplan::exec::prepared::PreparedOperands;
use larql_vindex::format::vindex3::opplan::ComponentOpPlan;

use super::runner::Residuals;
use crate::error::LqlError;

/// One query head's record at one attention write, kept so the decomposition can run after the steps.
#[derive(Debug, Clone)]
pub(super) struct KeptHead {
    pub(super) head: usize,
    pub(super) kv_head: usize,
    pub(super) source_start: usize,
    pub(super) weights: Vec<f32>,
    pub(super) sink: f32,
    pub(super) values: Vec<f32>,
    pub(super) gate: Option<Vec<f32>>,
}

/// The head records a run keeps for decomposition, by `(layer, position)`, in the order the kernel fired them.
#[derive(Debug, Default)]
pub(super) struct HeadBuffer {
    pub(super) at: BTreeSet<usize>,
    pub(super) kept: BTreeMap<(usize, usize), Vec<KeptHead>>,
}

impl HeadBuffer {
    pub(super) fn keep(&mut self, layer: usize, record: &AttentionHeadRecord<'_>) {
        if !self.at.contains(&record.position) {
            return;
        }
        self.kept
            .entry((layer, record.position))
            .or_default()
            .push(KeptHead {
                head: record.head,
                kv_head: record.kv_head,
                source_start: record.source_start,
                weights: record.weights.to_vec(),
                sink: record.sink,
                values: record.values.to_vec(),
                gate: record.gate.map(<[f32]>::to_vec),
            });
    }
}

/// The lens at `position`: the layer output after every layer (the FFN write's `after`, times the layer scale
/// where the program applies one) through the image's own final norm and output head — the function the
/// decode exit calls, so the last layer's row is the run's logits.
/// The refusal of a lens over an image with nothing to read through.
const NO_HEAD: &str = "the image carries no output head, so there is nothing to read";

pub(super) fn lens<B: PlanBackend + ?Sized>(
    ops: &PreparedOperands,
    backend: &B,
    residual: &Residuals,
    position: usize,
) -> Result<Vec<(usize, Vec<f32>)>, LqlError> {
    let mut rows = Vec::new();
    for (&(layer, site, at), write) in &residual.writes {
        if site != SublayerSite::Ffn || at != position {
            continue;
        }
        let logits = ops
            .head_logits(backend, &write.leaving())
            .map_err(|e| LqlError::exec("lens head pass", e))?
            .ok_or(LqlError::Execution(NO_HEAD.into()))?;
        rows.push((layer, logits));
    }
    Ok(rows)
}

/// Each kept attention write decomposed into its query heads' shares `c′_h` (the head-sum law: through
/// `o_proj`, and through the post-attention norm where the layer has one), by `(layer, position)`.
pub(super) fn head_writes<B: PlanBackend + ?Sized>(
    ops: &PreparedOperands,
    plan: &ComponentOpPlan,
    backend: &B,
    buffer: &HeadBuffer,
    residual: &Residuals,
) -> Result<BTreeMap<(usize, usize), HeadWrite>, LqlError> {
    let mut stats = HeadStats::new(ops, plan, backend, None, 0).retaining_children();
    let mut out = BTreeMap::new();
    for (&(layer, position), heads) in &buffer.kept {
        // The run keeps the stream at every position it keeps heads at, so a missing write is a program
        // that does not write a single-stream attention residual there: refused, never skipped.
        let write = residual
            .writes
            .get(&(layer, SublayerSite::Attention, position))
            .ok_or(LqlError::Execution(format!(
                "layer {layer} position {position}: the program reported no attention write to decompose"
            )))?;
        for kept in heads {
            stats.attention_head(
                layer,
                AttentionHeadRecord {
                    position,
                    head: kept.head,
                    kv_head: kept.kv_head,
                    source_start: kept.source_start,
                    weights: &kept.weights,
                    sink: kept.sink,
                    values: &kept.values,
                    gate: kept.gate.as_deref(),
                    source_values: &[],
                    query: &[],
                    source_keys: &[],
                    query_unpositioned: None,
                    key_unpositioned: None,
                },
            );
        }
        let record = CarrierWriteRecord {
            layer,
            site: SublayerSite::Attention,
            position,
            delta: &write.delta,
            after: &write.after,
            layer_scale: write.layer_scale,
            normalised: write.normalised.as_deref(),
            layer_input: write.layer_input.as_deref(),
        };
        if let Some(decomposed) = stats.finish_write(&record) {
            out.insert((layer, position), decomposed);
        }
        if let Some(e) = stats.failure() {
            return Err(LqlError::Execution(format!(
                "layer {layer} position {position}: the head decomposition refused: {e}"
            )));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::super::runner::Write;
    use super::*;
    use crate::executor::vindex3::v3_continuation;
    use crate::executor::Session;

    /// A decomposition the head reader cannot make, and a kept head with no write to decompose, are errors.
    #[test]
    fn a_decomposition_that_cannot_be_made_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let container =
            larql_vindex::format::vindex3::fixtures::bf16_container_with_q8_pack(dir.path());
        let mut s = Session::new();
        // A Windows path's separators are escapes inside an LQL string.
        let path = container.display().to_string().replace('\\', "\\\\");
        let use_it = crate::parse(&format!("USE \"{path}\";")).unwrap();
        s.execute(&use_it).unwrap();
        let bound = s.v3_bound("test").unwrap();
        let continuation = v3_continuation(bound.runtime).unwrap();
        let session = bound.runtime.session(&continuation).unwrap();
        let hidden = session.operands().hidden();
        let one_head = KeptHead {
            head: 0,
            kv_head: 0,
            source_start: 0,
            weights: vec![1.0],
            sink: 0.0,
            values: vec![0.0; 8],
            gate: None,
        };
        let buffer = HeadBuffer {
            at: [0].into(),
            kept: [((0, 0), vec![one_head])].into(),
        };
        let decompose = |residual: &Residuals| {
            head_writes(
                session.operands(),
                bound.runtime.plan(),
                session.backend(),
                &buffer,
                residual,
            )
            .unwrap_err()
            .to_string()
        };
        assert!(decompose(&Residuals::default()).contains("no attention write"));
        let mut residual = Residuals::default();
        let zero = Write {
            after: vec![0.0; hidden],
            delta: vec![0.0; hidden],
            layer_scale: None,
            normalised: None,
            layer_input: None,
        };
        residual
            .writes
            .insert((0, SublayerSite::Attention, 0), zero);
        // One head's record for a layer of eight.
        assert!(decompose(&residual).contains("the head decomposition refused"));
    }

    #[test]
    fn a_layer_output_carries_the_layer_scale() {
        let write = Write {
            after: vec![1.0, -2.0],
            delta: vec![0.0, 0.0],
            layer_scale: Some(0.5),
            normalised: None,
            layer_input: None,
        };
        assert_eq!(write.leaving(), [0.5, -1.0]);
    }

    #[test]
    fn a_residual_the_block_normalises_leaves_as_the_norm_not_the_sum() {
        let write = Write {
            after: vec![1.0, -2.0],
            delta: vec![0.0, 0.0],
            layer_scale: None,
            normalised: Some(vec![0.25, 4.0]),
            layer_input: None,
        };
        assert_eq!(write.leaving(), [0.25, 4.0]);
    }
}
