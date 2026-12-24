//! The placement a declared block form gives a stack, and the operand sets
//! it refuses. Also the mixer-only evidence, which has its own reader.

use crate::format::vindex3::graph::roles::{
    declared_norm_placement, mixer_norm_placement_evidence, shared_norm_placement_evidence,
    NormPlacement,
};
use larql_models::config::{BlockForm, NormTarget, SublayerOrder};

fn form(order: SublayerOrder, norm_target: NormTarget) -> BlockForm {
    BlockForm {
        order,
        norm_target,
        ..BlockForm::default()
    }
}

#[test]
fn an_undeclared_block_keeps_what_its_operands_show() {
    for evidence in [
        NormPlacement::PreOnly,
        NormPlacement::PrePost,
        NormPlacement::PostOnly,
    ] {
        assert_eq!(
            declared_norm_placement(evidence, &BlockForm::default()),
            Ok(evidence)
        );
    }
}

#[test]
fn a_declared_form_needs_exactly_the_two_norm_operands() {
    for (declared, placement) in [
        (
            form(SublayerOrder::Sequential, NormTarget::Carrier),
            NormPlacement::PostResidual,
        ),
        (
            form(SublayerOrder::Parallel, NormTarget::Branch),
            NormPlacement::PreParallel,
        ),
    ] {
        assert_eq!(
            declared_norm_placement(NormPlacement::PreOnly, &declared),
            Ok(placement)
        );
        let refused = declared_norm_placement(NormPlacement::PrePost, &declared).unwrap_err();
        assert!(
            refused.contains(&format!("{placement:?}")) && refused.contains("PrePost"),
            "{refused}"
        );
    }
}

#[test]
fn a_parallel_block_with_carrier_norms_is_refused() {
    let refused = declared_norm_placement(
        NormPlacement::PreOnly,
        &form(SublayerOrder::Parallel, NormTarget::Carrier),
    )
    .unwrap_err();
    assert!(refused.contains("no judged form"), "{refused}");
}

/// One norm is a complete estate only for the family that declares it.
#[test]
fn a_shared_norm_is_read_only_where_it_is_declared() {
    let evidence = |names: &[&str]| shared_norm_placement_evidence(names.iter().copied());
    let shared = |order, norm_target| BlockForm {
        shared_branch_norm: true,
        ..form(order, norm_target)
    };
    let one = evidence(&["0.ln_1.weight", "0.ln_1.bias", "0.attn.q_proj.weight"]).unwrap();
    assert_eq!(one, NormPlacement::PreParallelShared);
    let parallel = shared(SublayerOrder::Parallel, NormTarget::Branch);
    assert_eq!(declared_norm_placement(one, &parallel), Ok(one));

    let second = evidence(&["0.ln_1.weight", "0.ln_2.weight"]).unwrap_err();
    assert!(
        second.contains("`0.ln_2.weight` is a second one"),
        "{second}"
    );
    let none = evidence(&["0.attn.q_proj.weight"]).unwrap_err();
    assert!(none.contains("no per-layer norm operands"), "{none}");

    for (evidence, form) in [
        (one, shared(SublayerOrder::Sequential, NormTarget::Branch)),
        (one, shared(SublayerOrder::Parallel, NormTarget::Carrier)),
        (NormPlacement::PreOnly, parallel),
    ] {
        let refused = declared_norm_placement(evidence, &form).unwrap_err();
        assert!(refused.contains("shared by both branches"), "{refused}");
    }
}

#[test]
fn a_mixer_only_stack_needs_its_own_norm_and_no_other() {
    let evidence = |names: &[&str]| mixer_norm_placement_evidence(names.iter().copied());
    assert_eq!(
        evidence(&["0.norm.weight", "0.mixer.in_proj.weight"]),
        Ok(NormPlacement::PreMixer)
    );
    let both = evidence(&["0.norm.weight", "0.input_layernorm.weight"]).unwrap_err();
    assert!(both.contains("not a mixer-only placement"), "{both}");
    let none = evidence(&["0.mixer.in_proj.weight"]).unwrap_err();
    assert!(none.contains("no per-layer norm operands"), "{none}");
}
