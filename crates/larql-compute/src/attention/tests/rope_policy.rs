//! The rotary plan follows the declared policy, not a fraction alone.

use larql_models::config::architecture_prelude::*;
use larql_models::config::{ModelConfig, PositionPolicy, RotaryFrequencyBasis};
use larql_models::{detect_from_json, ModelArchitecture};

use super::{assert_all_match_block, Model};
use crate::attention::rope::{
    apply_rope_plan, layer_rope_plan, RopeFreqPlan, UnsupportedPosition, UNIT_AMPLITUDE,
};

const FULL_LAYER: usize = 1;
const HEAD_DIM: usize = 64;
const THETA: f64 = 1_000_000.0;

fn proportional_json() -> serde_json::Value {
    serde_json::json!({
        "model_type": "gemma4_text",
        "hidden_size": 256,
        "num_hidden_layers": 6,
        "intermediate_size": 256,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": HEAD_DIM,
        "global_head_dim": HEAD_DIM,
        "sliding_window": 4,
        "rope_parameters": {
            "full_attention": {
                "rope_type": "proportional",
                "partial_rotary_factor": 0.25,
                "rope_theta": THETA
            },
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0}
        },
        "layer_types": [
            "sliding_attention", "full_attention", "sliding_attention",
            "full_attention", "sliding_attention", "full_attention"
        ],
    })
}

/// transformers `_compute_proportional_rope_parameters`: `base^(2i/head_dim)`
/// for the first `factor * head_dim // 2` pairs, zero up to `head_dim / 2`.
#[test]
fn proportional_layers_use_head_width_frequencies() {
    let arch = detect_from_json(&proportional_json());
    let plan = layer_rope_plan(&*arch, FULL_LAYER, HEAD_DIM).unwrap();
    assert_eq!(plan.inv_freq.len(), HEAD_DIM / 2);
    assert_eq!(plan.amplitude, UNIT_AMPLITUDE);
    // The kernels rotate the whole head; the zero pairs are the identity.
    assert_eq!(plan.kernel_rotary_dim(HEAD_DIM), 0);
    for (i, f) in plan.inv_freq.iter().enumerate() {
        let want = if i < HEAD_DIM / 8 {
            THETA.powf(-2.0 * i as f64 / HEAD_DIM as f64)
        } else {
            0.0
        };
        assert!((f - want).abs() < 1e-12, "pair {i}: {f} vs {want}");
    }
    let sliding = layer_rope_plan(&*arch, 0, HEAD_DIM).unwrap();
    assert!(sliding.inv_freq.iter().all(|f| *f > 0.0));
}

/// Dimension `i` pairs with `i + head_dim/2`. The prefix pairing would leave
/// the second half of the head alone.
#[test]
fn proportional_layers_pair_across_the_whole_head() {
    let arch = detect_from_json(&proportional_json());
    let plan = layer_rope_plan(&*arch, FULL_LAYER, HEAD_DIM).unwrap();
    let mut x = ndarray::Array2::<f32>::zeros((1, HEAD_DIM));
    x[[0, 0]] = 1.0;
    let out = apply_rope_plan(&x, 1, HEAD_DIM, 3, &plan);
    assert!((out[[0, 0]] - 3f32.cos()).abs() < 1e-6);
    assert!((out[[0, HEAD_DIM / 2]] - 3f32.sin()).abs() < 1e-6);
}

#[test]
fn all_entry_points_agree_on_a_proportional_model() {
    assert_all_match_block(&Model::new(proportional_json(), |_| {}));
}

/// `partial_rotary_factor` is a config fact, so it applies to a family that
/// overrides nothing. Its basis there is the rotary width.
#[test]
fn a_plain_partial_rotary_reaches_families_without_an_override() {
    let arch = detect_from_json(&serde_json::json!({
        "model_type": "llama",
        "hidden_size": 256,
        "num_hidden_layers": 2,
        "intermediate_size": 256,
        "num_attention_heads": 4,
        "partial_rotary_factor": 0.5,
        "rope_theta": 10000.0,
    }));
    let plan = layer_rope_plan(&*arch, 0, HEAD_DIM).unwrap();
    assert_eq!(plan.inv_freq.len(), HEAD_DIM / 4);
    assert_eq!(plan.kernel_rotary_dim(HEAD_DIM), HEAD_DIM / 2);
    let want = 10000f64.powf(-2.0 / (HEAD_DIM as f64 / 2.0));
    assert!((plan.inv_freq[1] - want).abs() < 1e-12);
}

#[test]
fn an_unscheduled_layer_does_not_rotate() {
    let arch = detect_from_json(&serde_json::json!({
        "model_type": "llama",
        "hidden_size": 256,
        "num_hidden_layers": 2,
        "intermediate_size": 256,
        "num_attention_heads": 4,
        "no_rope_layers": [1, 0],
    }));
    let rotating = layer_rope_plan(&*arch, 0, HEAD_DIM).unwrap();
    assert!(rotating.inv_freq.iter().all(|f| *f > 0.0));
    let still = layer_rope_plan(&*arch, 1, HEAD_DIM).unwrap();
    assert!(still.inv_freq.iter().all(|f| *f == 0.0));
}

#[test]
fn relative_position_is_refused_by_name() {
    let arch = detect_from_json(&serde_json::json!({
        "model_type": "llama",
        "hidden_size": 256,
        "num_hidden_layers": 2,
        "intermediate_size": 256,
        "num_attention_heads": 4,
        "d_rel": 16,
        "rel_extent": 1024,
    }));
    let err = layer_rope_plan(&*arch, 1, HEAD_DIM).unwrap_err();
    let text = err.to_string();
    assert!(
        text.contains("layer 1") && text.contains("relative position"),
        "{text}"
    );
    let layer: crate::pipeline_layer::UnsupportedLayer = err.into();
    assert_eq!(layer.to_string(), text);
}

/// Neither BLOOM's score bias nor GPT-J's adjacent pairs is a frequency
/// plan this path could run.
#[test]
fn position_schemes_without_a_rotate_half_plan_are_refused_by_name() {
    for (model_type, words) in [
        ("bloom", "ALiBi"),
        ("gptj", "adjacent pairs over 64 dimensions"),
    ] {
        let arch = detect_from_json(&serde_json::json!({
            "model_type": model_type,
            "n_embd": 1024,
            "n_layer": 2,
            "n_head": 16,
        }));
        let text = layer_rope_plan(&*arch, 1, HEAD_DIM)
            .unwrap_err()
            .to_string();
        assert!(text.contains("layer 1") && text.contains(words), "{text}");
    }
}

#[test]
fn a_routing_refusal_keeps_its_own_words() {
    let routing = crate::UnsupportedRouting {
        kind: larql_models::MoeRouterKind::Sigmoid,
    };
    let text = routing.to_string();
    let layer: crate::pipeline_layer::UnsupportedLayer = routing.into();
    assert_eq!(layer.to_string(), text);
}

/// An architecture that answers one position policy for every layer, for the
/// combinations no family declares today.
struct FixedPolicy {
    config: ModelConfig,
    policy: PositionPolicy,
}

impl FixedPolicy {
    /// `yarn` adds a YaRN block beside the policy.
    fn new(policy: PositionPolicy, yarn: bool) -> Self {
        let mut json = serde_json::json!({
            "model_type": "llama",
            "hidden_size": 256,
            "num_hidden_layers": 1,
            "intermediate_size": 256,
            "num_attention_heads": 4,
        });
        if yarn {
            json["rope_scaling"] = serde_json::json!({
                "rope_type": "yarn",
                "factor": 32.0,
                "original_max_position_embeddings": 4096,
            });
        }
        Self {
            config: detect_from_json(&json).config().clone(),
            policy,
        }
    }

    fn plan(&self) -> Result<RopeFreqPlan, UnsupportedPosition> {
        layer_rope_plan(self, 0, HEAD_DIM)
    }
}

impl ArchitectureCore for FixedPolicy {
    fn family(&self) -> &str {
        "fixed-policy-test"
    }
    fn config(&self) -> &ModelConfig {
        &self.config
    }
}
impl TensorKeys for FixedPolicy {}
impl Norms for FixedPolicy {}
impl Position for FixedPolicy {
    fn position_policy_for_layer(&self, _layer: usize) -> PositionPolicy {
        self.policy
    }
}
impl Attention for FixedPolicy {}
impl FeedForward for FixedPolicy {}
impl LatentAttention for FixedPolicy {}
impl Embeddings for FixedPolicy {}
impl ModelArchitecture for FixedPolicy {}

fn mrope(basis: RotaryFrequencyBasis) -> PositionPolicy {
    PositionPolicy::MRope {
        theta: THETA,
        rotary_fraction: 0.5,
        basis,
        section: [6, 5, 5],
        interleaved: true,
    }
}

/// On text all three axes carry the same position, so the multi-axis rotary is
/// the partial rotary of the same fraction.
#[test]
fn a_multi_axis_rotary_is_the_partial_rotary_on_text() {
    let multi = FixedPolicy::new(mrope(RotaryFrequencyBasis::RotaryWidth), false);
    let partial = FixedPolicy::new(
        PositionPolicy::PartialRope {
            theta: THETA,
            rotary_fraction: 0.5,
            basis: RotaryFrequencyBasis::RotaryWidth,
        },
        false,
    );
    assert_eq!(
        multi.plan().unwrap().inv_freq,
        partial.plan().unwrap().inv_freq
    );
}

#[test]
fn head_width_combinations_with_no_definition_are_refused() {
    let multi = FixedPolicy::new(mrope(RotaryFrequencyBasis::HeadWidth), false);
    let error = multi.plan().unwrap_err().to_string();
    assert!(error.contains("no defined section mapping"), "{error}");

    let scaled = FixedPolicy::new(
        PositionPolicy::PartialRope {
            theta: THETA,
            rotary_fraction: 0.25,
            basis: RotaryFrequencyBasis::HeadWidth,
        },
        true,
    );
    let error = scaled.plan().unwrap_err().to_string();
    assert!(error.contains("cannot be combined"), "{error}");
}
