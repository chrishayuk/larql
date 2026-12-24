//! Construction of a latent-attention layer.

use super::super::super::graph::roles::OperandRole;
use super::super::super::graph::surface::MlaSurface;
use super::super::{MlaOp, MlaQueryProjection, OperandRef};

pub(super) fn mla_op(m: MlaSurface, operand: &dyn Fn(OperandRole) -> OperandRef) -> MlaOp {
    MlaOp {
        num_heads: m.num_heads,
        kv_lora_rank: m.kv_lora_rank,
        qk_nope_head_dim: m.qk_nope_head_dim,
        qk_rope_head_dim: m.qk_rope_head_dim,
        v_head_dim: m.v_head_dim,
        // The form is the DECLARATION's; closure has already
        // held the shipped operands to it, so the roles read
        // here are the ones the declaration made required.
        query: match m.query.rank() {
            None => MlaQueryProjection::Direct {
                q_proj: operand(OperandRole::MlaQProj),
            },
            Some(_) => MlaQueryProjection::LowRank {
                q_a_proj: operand(OperandRole::MlaQAProj),
                q_a_norm: operand(OperandRole::MlaQANorm),
                q_b_proj: operand(OperandRole::MlaQBProj),
                q_a_norm_eps: m.query.norm_eps(),
            },
        },
        kv_a_proj: operand(OperandRole::MlaKvAProj),
        kv_b_proj: operand(OperandRole::MlaKvBProj),
        kv_a_norm: operand(OperandRole::MlaKvANorm),
        out_proj: operand(OperandRole::MlaOutProj),
        // Present exactly when the surface declares the gate;
        // an undeclared `g_proj` never reaches here (closure
        // refuses it by name).
        output_gate: m.output_gate.map(|_| operand(OperandRole::MlaOutputGate)),
        kv_a_norm_eps: m.kv_a_norm_eps,
    }
}
