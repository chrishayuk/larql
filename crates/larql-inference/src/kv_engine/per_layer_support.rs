//! The refusal the per-layer K/V paths owe a model they would run wrongly.
//!
//! Those paths give every layer its own K/V cache and rotate it. A layer that
//! attends another layer's K/V, or declares a position scheme no kernel here
//! implements, comes out finite and wrong, so the model is refused before the
//! first layer runs.

use larql_compute::attention::rope::{layer_rope_plan, UnsupportedPosition};
use larql_execution::{BoxRefusal, ExecutionRefusal, RefusalKind};
use larql_models::ModelArchitecture;

/// Why the per-layer K/V paths cannot serve a model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PerLayerKvUnsupported {
    /// `layer` attends the K/V of `source` instead of its own.
    SharedKv {
        layer: usize,
        source: usize,
    },
    Position(UnsupportedPosition),
}

impl std::fmt::Display for PerLayerKvUnsupported {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::SharedKv { layer, source } => write!(
                f,
                "this model shares K/V across layers (layer {layer} attends the K/V of layer \
                 {source}) and the per-layer KV engines do not carry shared K/V; generate from \
                 a quantised vindex without a KV engine, which recomputes, or on the GPU"
            ),
            Self::Position(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for PerLayerKvUnsupported {}

impl ExecutionRefusal for PerLayerKvUnsupported {
    /// The operands are well formed; another executor serves them.
    fn kind(&self) -> RefusalKind {
        RefusalKind::Unsupported
    }
}

/// Refuse `arch` when a per-layer K/V path would run it wrongly.
///
/// Belongs at the head of every per-layer prefill, after any coarse dispatch
/// has declined: a backend that carries shared K/V itself is entitled to serve
/// the model.
pub fn require_per_layer_kv(arch: &dyn ModelArchitecture) -> Result<(), BoxRefusal> {
    for layer in 0..arch.config().num_layers {
        if let Some(source) = arch.kv_shared_source_layer(layer) {
            return Err(Box::new(PerLayerKvUnsupported::SharedKv { layer, source }));
        }
        layer_rope_plan(arch, layer, arch.head_dim_for_layer(layer))
            .map_err(|e| Box::new(PerLayerKvUnsupported::Position(e)) as BoxRefusal)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use larql_models::detect_from_json;
    use larql_models::test_fixtures::synthetic_e2b_like_arch_json;

    #[test]
    fn a_kv_sharing_model_is_refused_by_name_and_told_where_to_go() {
        let arch = detect_from_json(&synthetic_e2b_like_arch_json());
        let err = require_per_layer_kv(&*arch).unwrap_err();
        assert_eq!(err.kind(), RefusalKind::Unsupported);
        let text = err.to_string();
        assert!(
            text.contains("layer 2 attends the K/V of layer 0"),
            "{text}"
        );
        assert!(text.contains("without a KV engine"), "{text}");
    }

    #[test]
    fn an_unimplemented_position_scheme_is_refused() {
        let arch = detect_from_json(&serde_json::json!({
            "model_type": "llama", "hidden_size": 8, "num_hidden_layers": 2,
            "intermediate_size": 16, "num_attention_heads": 2,
            "d_rel": 4, "rel_extent": 64,
        }));
        let err = require_per_layer_kv(&*arch).unwrap_err();
        assert_eq!(err.kind(), RefusalKind::Unsupported);
        assert!(err.to_string().contains("relative position"), "{err}");
    }

    #[test]
    fn an_ordinary_model_passes() {
        let weights = crate::test_utils::make_test_weights();
        assert!(require_per_layer_kv(&*weights.arch).is_ok());
    }
}
