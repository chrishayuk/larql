//! The production query over another layer's rows.

use super::super::backend::{HeadIntervene, SharedKvStepCall};
use super::super::cpu::physical::project_matrix;
use super::super::observe::AttentionHeadRecord;
use super::{condition_qk_in_place, ProductionBackend};
use crate::error::VindexError;

impl ProductionBackend {
    pub(super) fn shared_kv_step(
        step: SharedKvStepCall<'_>,
        tap: Option<&mut dyn FnMut(AttentionHeadRecord<'_>)>,
        head_intervene: Option<&mut HeadIntervene<'_>>,
    ) -> Result<Vec<f32>, VindexError> {
        let call = &step.op;
        let pre = &call.inputs[0];
        let q_rows = call.num_q_heads * call.head_dim;
        let mut q = project_matrix(&call.w_q, pre, q_rows, call.hidden)?;
        condition_qk_in_place(call, step.position, &mut q, &mut [])?;
        Self::attend_position_tapped(
            call,
            step.position,
            &q,
            |p| step.rows().key(p),
            |p| step.rows().value(p),
            pre,
            None,
            tap,
            head_intervene,
        )
    }
}
