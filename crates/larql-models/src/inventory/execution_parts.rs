//! The two component-level parts of a resolved execution that only some
//! families have: the routed-FFN facts and the Multi-Latent Attention
//! geometry.

use serde::{Deserialize, Serialize};

/// The routed-FFN (mixture-of-experts) execution facts, resolved once
/// from the architecture. Every field is a judged semantic the executor
/// reads — none is re-derived from operand names downstream.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MoeExecution {
    /// Multiplier on the routed-expert branch (`routed_scaling_factor`).
    /// `None` when undeclared — never 1.0, which is a different claim.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub branch_scale: Option<f64>,
    /// Leading layers that run a dense MLP instead of the routed block
    /// (`first_k_dense_replace`). `None` when the checkpoint declares no
    /// prefix; `Some(0)` is a declared absence of one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dense_prefix_layers: Option<usize>,
    /// Routed experts per layer.
    pub experts: usize,
    /// Experts selected per token.
    pub top_k: usize,
    /// Per-expert intermediate width.
    pub expert_intermediate_size: usize,
    /// How router logits become selected experts and weights.
    pub router_kind: crate::config::MoeRouterKind,
    /// Whether the selected weights are normalised to sum to one.
    pub routing_policy: crate::config::ExpertRoutingPolicy,
    /// Whether the router carries an additive bias on its logits.
    pub router_bias: bool,
    /// How the experts are stored (per-expert tensors, packed MXFP4, packed
    /// BF16).
    pub expert_format: crate::config::ExpertFormat,
    /// How a fused `gate_up` operand splits into its branches; `None` when
    /// no fused operand exists.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gate_up_layout: Option<crate::config::GateUpLayout>,
    /// Always-active experts alongside the routed ones.
    pub shared_experts: usize,
    /// The width of that always-active branch, resolved once by
    /// [`ModelArchitecture::shared_expert_intermediate_size`](crate::config::ModelArchitecture::shared_expert_intermediate_size)
    /// — the checkpoint's own key where it declares one, the
    /// count-times-routed-width convention where it declares a count
    /// instead. `None` iff [`Self::shared_experts`] is zero.
    ///
    /// Carried rather than re-derived downstream: the two conventions
    /// disagree by 4x on Qwen1.5-MoE, so a second derivation is a second
    /// answer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shared_expert_intermediate_size: Option<usize>,
    /// The gate on that branch's output, where the family runs one
    /// (Qwen MoE's `sigmoid(shared_expert_gate(x)) *`). `None` = summed
    /// unscaled, the DeepSeek/Kimi form.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shared_expert_gate: Option<crate::config::SharedExpertGateSpec>,
    /// A dense MLP summed with the expert block every layer (Gemma 4 A4B).
    pub hybrid: bool,
    /// Where the ROUTED experts run: at `hidden_size`, or behind a
    /// bottleneck of their own width (Kimi-K3's
    /// `routed_expert_hidden_size`).
    ///
    /// This is the authority every routed expert-bank shape is sized
    /// from. It is not a hint that a wrapper operand exists: the form is
    /// declared by config, and a checkpoint shipping wrapper tensors
    /// under [`RoutedExpertForm::Uniform`](crate::config::RoutedExpertForm::Uniform)
    /// fails operand closure rather than being re-read as latent.
    ///
    /// The router and the shared experts are deliberately NOT sized from
    /// this — both read the un-projected block input at `hidden_size`,
    /// and the shared branch is summed only after the up-projection.
    #[serde(default, skip_serializing_if = "is_uniform_routed_form")]
    pub routed_expert_form: crate::config::RoutedExpertForm,
}

/// Serde skip predicate: the uniform form is the overwhelming default,
/// and omitting it keeps every non-latent container byte-unchanged.
fn is_uniform_routed_form(form: &crate::config::RoutedExpertForm) -> bool {
    !form.is_latent()
}

/// Multi-Latent Attention geometry, resolved once from the architecture.
/// `None` on [`ResolvedExecution::mla`] means the family runs ordinary
/// per-position K/V, not "MLA with defaulted dimensions" — every field
/// here is load-bearing for the compressed-KV operand shapes, and a
/// wrong-but-plausible default would silently accept a mis-shaped tensor.
///
/// Kimi Linear ships no `q_lora_rank` (`assert self.q_lora_rank is None`
/// in the checkpoint's own `modeling_kimi.py` — Q is one dense
/// projection, only K/V are low-rank compressed). A family that DOES
/// compress Q needed its own extension rather than a guess from this
/// one; [`MlaQueryForm`](crate::config::MlaQueryForm) is that extension,
/// carried in [`Self::query`] as a form rather than as a bare rank, so
/// that a layer without the factorisation cannot describe one.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MlaExecution {
    // (`query`'s serde default lives at `direct_query`, below.)
    /// Query/output head count (`num_attention_heads`) — the decompressed
    /// K/V side always produces this many heads' worth of output, not
    /// `num_key_value_heads`: MLA's compression is the efficiency
    /// mechanism, not a GQA-style head reduction after decompression.
    pub num_heads: usize,
    /// Compressed KV latent width (`kv_lora_rank`).
    pub kv_lora_rank: usize,
    /// Non-RoPE portion of the query/key head width.
    pub qk_nope_head_dim: usize,
    /// RoPE portion of the query/key head width, shared (MQA-style)
    /// across every head from the SAME compressed projection.
    pub qk_rope_head_dim: usize,
    /// Value head width — independent of the query/key head width; MLA's
    /// asymmetry is structural, not an approximation.
    pub v_head_dim: usize,
    /// Epsilon of the latent norm (`kv_a_layernorm`) that stands between
    /// the compressed cache and its decompression — the family's own
    /// reference value, NOT `rms_norm_eps` (see
    /// [`ModelArchitecture::mla_kv_a_norm_eps`](crate::config::ModelArchitecture::mla_kv_a_norm_eps)).
    ///
    /// `None` = this family's reference has not been read for it, and an
    /// executor must refuse rather than substitute the layer eps.
    /// Defaults for inventories written before it was recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_a_norm_eps: Option<f64>,
    /// Which query these layers build — one dense `q_proj`, or Kimi-K3's
    /// `q_a_proj` -> `q_a_layernorm` -> `q_b_proj` factorisation under a
    /// declared `q_lora_rank`.
    ///
    /// Resolved from the DECLARATION
    /// ([`ModelArchitecture::mla_query_form`](crate::config::ModelArchitecture::mla_query_form)),
    /// never from which operands the checkpoint ships: `q_proj` and
    /// `q_b_proj` share a row count and differ only in their columns.
    /// Defaults to `Direct` for inventories written before it was
    /// recorded, which is what those checkpoints declared.
    #[serde(default = "direct_query")]
    pub query: crate::config::MlaQueryForm,
    /// The output gate the checkpoint declares on its MLA layers
    /// (`mla_use_output_gate: true`), as the generic gated-attention
    /// operation it implements — the same spec the softmax family's
    /// `attn_output_gate` resolves to, judged from Kimi-K3's own reference
    /// ([`AttentionGateSpec::from_attention_input_sigmoid_before_output_projection`]).
    /// `None` = no gate: undeclared, or declared `false`. Defaults for
    /// inventories written before it was recorded. K3-REP-GATE-1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_gate: Option<crate::config::AttentionGateSpec>,
}

/// `serde` default for [`MlaExecution::query`]: what every inventory
/// written before the query form was recorded declared.
fn direct_query() -> crate::config::MlaQueryForm {
    crate::config::MlaQueryForm::Direct
}
