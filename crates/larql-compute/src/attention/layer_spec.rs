//! Per-layer attention facts, resolved once for every CPU attention path.
//!
//! The block, prefill and decode-step paths each used to ask the architecture
//! these questions themselves, and a path that forgot one ran a different
//! model without any error: prefill dropped the sliding window and the
//! attention sinks, and the packed decode step dropped the window. A path that
//! takes its facts from [`AttentionLayerSpec`] cannot omit one silently.

use std::collections::HashMap;

use larql_models::ModelArchitecture;
use ndarray::Array2;

use super::rope::{apply_rope_plan, layer_rope_plan, RopeFreqPlan};

/// Everything a CPU attention path needs to know about one layer besides its
/// weights.
pub struct AttentionLayerSpec<'a> {
    pub head_dim: usize,
    pub num_q: usize,
    pub num_kv: usize,
    /// Query heads served by each K/V head.
    pub reps: usize,
    /// Multiplier on the raw Q·K scores.
    pub scale: f64,
    pub softcap: Option<f32>,
    /// Keys a query may attend, counting itself; `None` is the full prefix.
    pub window: Option<usize>,
    /// One learned softmax logit per query head, for families that have them.
    pub sinks: Option<&'a [f32]>,
    /// Added to the Q/K norm weights (`1 + w` families).
    pub qk_norm_offset: f32,
    pub rope: RopeFreqPlan,
}

impl<'a> AttentionLayerSpec<'a> {
    /// Resolve `layer`, or `None` when the model declares a position scheme
    /// these paths cannot run. The reason goes to stderr because the attention
    /// signatures report failure as `None`.
    pub fn resolve(
        arch: &dyn ModelArchitecture,
        vectors: &'a HashMap<String, Vec<f32>>,
        layer: usize,
    ) -> Option<Self> {
        let head_dim = arch.head_dim_for_layer(layer);
        let num_q = arch.num_q_heads_for_layer(layer);
        let num_kv = arch.num_kv_heads_for_layer(layer);
        let rope = layer_rope_plan(arch, layer, head_dim)
            .map_err(|e| eprintln!("[larql] attention refused: {e}"))
            .ok()?;
        let qk_offset = arch.qk_norm_weight_offset();
        Some(Self {
            head_dim,
            num_q,
            num_kv,
            reps: num_q / num_kv,
            scale: if arch.attention_multiplier() != 1.0 {
                arch.attention_multiplier() as f64
            } else {
                arch.attention_scale_for_layer(layer)
            },
            softcap: arch.attn_logit_softcapping(),
            window: crate::forward_overrides::effective_attention_window_for_layer(arch, layer),
            sinks: super::sinks::resolve(arch.attn_sinks_key(layer), vectors, num_q, layer),
            qk_norm_offset: if qk_offset != 0.0 {
                qk_offset
            } else {
                arch.norm_weight_offset()
            },
            rope,
        })
    }

    /// [`Self::resolve`] for a path that projects its own K/V, refusing a layer
    /// declared to attend another layer's. Such a layer's own K/V projections
    /// are present in the checkpoint but unused by the model, so running it on
    /// them answers for a different one.
    pub(crate) fn resolve_own_kv(
        arch: &dyn ModelArchitecture,
        vectors: &'a HashMap<String, Vec<f32>>,
        layer: usize,
    ) -> Option<Self> {
        if let Some(source) = arch.kv_shared_source_layer(layer) {
            eprintln!(
                "[larql] attention refused: layer {layer} attends the K/V of layer {source}, \
                 which this path does not carry; use the recompute path or a GPU decode"
            );
            return None;
        }
        Self::resolve(arch, vectors, layer)
    }

    /// Rotate Q (`heads = num_q`) or K (`heads = num_kv`) with row 0 at
    /// absolute position `position`.
    pub fn rotate(&self, x: &Array2<f32>, heads: usize, position: usize) -> Array2<f32> {
        apply_rope_plan(x, heads, self.head_dim, position, &self.rope)
    }

    /// Q/K norm in the reduction the architecture declares; the identity when
    /// the layer has no such norm.
    pub fn qk_norm(
        &self,
        arch: &dyn ModelArchitecture,
        weight: Option<&Vec<f32>>,
        x: Array2<f32>,
        heads: usize,
    ) -> Array2<f32> {
        match weight {
            Some(w) => crate::residual::rms_norm_qk_for_arch(
                &x,
                w,
                heads,
                self.head_dim,
                self.qk_norm_offset,
                arch,
            ),
            None => x,
        }
    }
}
