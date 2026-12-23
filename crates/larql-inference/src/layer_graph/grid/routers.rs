//! The client-side routers of a remote-expert generation.

use larql_models::ModelWeights;

use super::config::GridRuntimeConfig;
use crate::ffn::moe_remote::{MoeRouterWeights, RemoteMoeError};

/// Every layer's router, resolved before the first token so a model this path
/// cannot route is refused instead of losing its experts. `None` is a layer the
/// architecture declares no router for.
///
/// `LARQL_MOE_TOP_K=<N>` overrides the architecture-default top_k at runtime
/// (clamped to `[1, arch_top_k]`).  Cheap accuracy/speed knob — Gemma 4 ships
/// with top_k=8; testing top_k=4 cuts active experts in half for a roughly
/// 2× server-compute speedup at the cost of some routing fidelity.
pub(super) fn build_routers<'a>(
    weights: &'a ModelWeights,
    config: &GridRuntimeConfig,
) -> Result<Vec<Option<MoeRouterWeights<'a>>>, RemoteMoeError> {
    (0..weights.num_layers)
        .map(|layer| {
            let router = crate::vindex::build_moe_router_weights(weights, &*weights.arch, layer)?;
            Ok(router.map(|router| MoeRouterWeights {
                top_k: config.moe_top_k(router.top_k),
                ..router
            }))
        })
        .collect()
}

/// `routers` for batched dispatch, which pairs them with the captures by
/// position: a gap would shift every later layer onto its neighbour's router.
pub(super) fn require_every_layer(
    routers: Vec<Option<MoeRouterWeights<'_>>>,
) -> Result<Vec<MoeRouterWeights<'_>>, RemoteMoeError> {
    routers
        .into_iter()
        .enumerate()
        .map(|(layer, router)| {
            router.ok_or_else(|| RemoteMoeError::RouterUnsupported {
                layer,
                detail: "batched dispatch needs experts on every layer".into(),
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::{
        make_test_gemma4_moe_weights, make_test_q4k_weights, GEMMA4_MOE_TOP_K,
    };

    fn config(moe_top_k_override: Option<usize>) -> GridRuntimeConfig {
        GridRuntimeConfig {
            moe_top_k_override,
            ..GridRuntimeConfig::from_env()
        }
    }

    #[test]
    fn every_layer_gets_its_router_with_the_top_k_override() {
        let weights = make_test_gemma4_moe_weights();
        for (over, want) in [(None, GEMMA4_MOE_TOP_K), (Some(1), 1)] {
            let routers = build_routers(&weights, &config(over)).expect("supported");
            let routers = require_every_layer(routers).expect("every layer is MoE");
            assert_eq!(routers.len(), weights.num_layers);
            assert!(routers.iter().all(|r| r.top_k == want));
        }
    }

    /// The router used to be looked up per token and a missing one read as a
    /// layer without experts.
    #[test]
    fn a_missing_router_stops_the_generation_before_it_starts() {
        let mut weights = make_test_gemma4_moe_weights();
        let key = weights.arch.moe_router_key(1).expect("MoE layer");
        weights.vectors.remove(&key).expect("the fixture has it");
        let Err(error) = build_routers(&weights, &config(None)) else {
            panic!("layer 1 has no router");
        };
        assert!(error.to_string().contains(&key), "{error}");
    }

    #[test]
    fn batched_dispatch_refuses_a_layer_without_experts() {
        let weights = make_test_q4k_weights();
        let routers = build_routers(&weights, &config(None)).expect("nothing to route");
        let Err(error) = require_every_layer(routers) else {
            panic!("a dense model has no routers");
        };
        assert!(error.to_string().contains("layer 0"), "{error}");
    }
}
