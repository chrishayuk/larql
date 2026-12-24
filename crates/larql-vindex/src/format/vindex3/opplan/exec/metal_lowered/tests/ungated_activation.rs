//! Which nonlinearities an ungated FFN lowers, and what it refuses by name.

use larql_models::config::Activation;
use larql_models::ExpertGatePolicy;

use super::super::plain_activation;
use larql_compute_metal::lowering::ffn::PlainActivation;

#[test]
fn each_gelu_lowers_to_its_own_kernel() {
    for (declared, lowered) in [
        (Activation::Silu, PlainActivation::Silu),
        (Activation::GeluTanh, PlainActivation::GeluTanh),
        (Activation::Gelu, PlainActivation::Gelu),
    ] {
        let got = plain_activation(declared, ExpertGatePolicy::Gated).unwrap();
        assert_eq!(got, lowered, "{declared:?}");
    }
}

#[test]
fn an_activation_with_no_ungated_kernel_is_refused_by_name() {
    let err = plain_activation(Activation::Relu, ExpertGatePolicy::Gated)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("no ungated kernel for activation Relu"),
        "{err}"
    );
}

/// A gate policy other than the default says how a gate combines; an FFN with
/// no gate cannot honour it.
#[test]
fn a_gate_policy_without_a_gate_is_refused_by_name() {
    let clamped = ExpertGatePolicy::ClampedGlu {
        limit: 7.0,
        alpha: 1.702,
    };
    let err = plain_activation(Activation::Silu, clamped)
        .unwrap_err()
        .to_string();
    assert!(err.contains("declares the gate policy ClampedGlu"), "{err}");
}
