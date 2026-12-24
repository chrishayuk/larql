//! The oracle's query over another layer's rows.

use super::super::backend::{HeadIntervene, SharedKvStepCall};
use super::super::kernels::{matvec, GateMutation};
use super::super::observe::AttentionHeadRecord;
use super::ReferenceBackend;
use crate::error::VindexError;

impl ReferenceBackend {
    pub(super) fn shared_kv_step(
        step: SharedKvStepCall<'_>,
        tap: Option<&mut dyn FnMut(AttentionHeadRecord<'_>)>,
        head_intervene: Option<&mut HeadIntervene<'_>>,
    ) -> Result<Vec<f32>, VindexError> {
        let call = &step.op;
        let pre = &call.inputs[0];
        let q_rows = call.num_q_heads * call.head_dim;
        let mut q = matvec(call.w_q.as_f32()?, q_rows, call.hidden, pre);
        Self::condition_qk(call, step.position, &mut q, &mut [], None)?;
        Self::attend_position_tapped(
            call,
            step.position,
            &q,
            &|p| step.rows().key(p),
            &|p| step.rows().value(p),
            pre,
            GateMutation::None,
            tap,
            head_intervene,
        )
    }
}
