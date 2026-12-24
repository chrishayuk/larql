//! Execution of [`SharedKvOp`]: a query over another layer's rows.

use super::super::SharedKvOp;
use super::accounting::Bound;
use super::backend::{
    AttentionCall, BiasCall, PlanBackend, QkNormCall, SharedKvStepCall, WeightSlice,
};
use super::kv::{HistoryRange, KvState};
use super::operands::OperandSource;
use super::prepared::FormatFor;
use super::rope_angles::RopeAngles;
use super::weights::{load_weight, LoadedWeight};
use crate::error::VindexError;
use larql_models::config::ParameterFreeQkNorm;

/// The layer computes no key or value, so its call has no such operand. A
/// kernel that projected one anyway would find no weights to read.
const NO_OPERAND: WeightSlice<'static> = WeightSlice::F32(&[]);

impl SharedKvOp {
    /// Which of the source's rows a step here may read.
    pub fn history(&self) -> HistoryRange {
        HistoryRange::of_span(self.span, self.window)
    }
}

/// What the layer reads. The K/V it ships and never reads is not loaded.
pub(in super::super) struct SharedKvOperands {
    pub(super) w_q: LoadedWeight,
    pub(super) w_o: LoadedWeight,
    pub(super) q_norm: Option<Vec<f32>>,
    pub(super) rope_angles: RopeAngles,
}

impl SharedKvOperands {
    pub(super) fn load(
        op: &SharedKvOp,
        store: OperandSource<'_>,
        format: FormatFor<'_>,
    ) -> Result<Self, VindexError> {
        Ok(Self {
            w_q: load_weight(store, &op.q, format(&op.q)?)?,
            w_o: load_weight(store, &op.o, format(&op.o)?)?,
            q_norm: op
                .q_norm
                .as_ref()
                .map(|norm| store.load(&norm.weight))
                .transpose()?,
            rope_angles: RopeAngles::default(),
        })
    }

    pub(super) fn bound<'a>(&'a self, op: &'a SharedKvOp) -> Vec<Bound<'a>> {
        vec![Bound::one(&op.q, &self.w_q), Bound::one(&op.o, &self.w_o)]
    }

    pub(super) fn loaded_matrices(&self) -> [&LoadedWeight; 2] {
        [&self.w_q, &self.w_o]
    }

    pub(super) fn glue_bytes(&self) -> usize {
        self.q_norm
            .as_ref()
            .map_or(0, |weight| std::mem::size_of_val(&weight[..]))
    }

    /// The resolved call, for the batch traversal and the decode step alike.
    pub(super) fn call<'a>(
        &'a self,
        op: &SharedKvOp,
        inputs: &'a [Vec<f32>],
        qk_norm_eps: f64,
        hidden: usize,
    ) -> AttentionCall<'a> {
        let qk_norm = match (&op.q_norm, &self.q_norm) {
            (Some(norm), Some(q_weight)) => Some(QkNormCall {
                scope: norm.scope,
                weight_offset: norm.weight_offset,
                q_weight,
                k_weight: &[],
            }),
            _ => None,
        };
        AttentionCall {
            inputs,
            hidden,
            num_q_heads: op.num_q_heads,
            num_kv_heads: op.num_kv_heads,
            head_dim: op.head_dim,
            w_q: self.w_q.slice(),
            w_k: NO_OPERAND,
            w_v: NO_OPERAND,
            w_o: self.w_o.slice(),
            qk_norm,
            parameter_free_qk_norm: ParameterFreeQkNorm::default(),
            qk_norm_eps,
            query_scale: op.query_scale,
            score_scale: op.score_scale,
            logit_softcapping: op.logit_softcapping,
            position: op.position,
            span: op.span,
            window: op.window,
            gate: None,
            bias: None::<BiasCall<'a>>,
            sinks: None,
            rope_angles: self.rope_angles,
        }
    }
}

/// Every position's output over the rows the source has already appended.
/// `from` skips positions whose output nothing reads: this layer leaves no
/// state behind, so they need not run at all.
#[allow(clippy::too_many_arguments)]
pub(super) fn attend_batch<B: PlanBackend + ?Sized, K: KvState + ?Sized>(
    op: &SharedKvOp,
    operands: &SharedKvOperands,
    inputs: &[Vec<f32>],
    qk_norm_eps: f64,
    hidden: usize,
    backend: &B,
    kv: &mut K,
    from: usize,
) -> Result<Vec<Vec<f32>>, VindexError> {
    let base = kv.position();
    kv.prepare_layer(op.source);
    let mut outputs = vec![Vec::new(); from];
    for offset in from..inputs.len() {
        let call = operands.call(op, &inputs[offset..=offset], qk_norm_eps, hidden);
        let step = SharedKvStepCall::new(call, base + offset, kv.rows(op.source))?;
        outputs.push(backend.attention_over_shared_kv(step, None, None)?);
    }
    Ok(outputs)
}
