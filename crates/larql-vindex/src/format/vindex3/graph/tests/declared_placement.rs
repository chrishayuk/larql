//! The placement a declared block form gives a stack, and the operand sets
//! it refuses. Also the mixer-only evidence, which has its own reader.

use crate::format::vindex3::graph::roles::{
    declared_norm_placement, mixer_norm_placement_evidence, NormPlacement,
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
