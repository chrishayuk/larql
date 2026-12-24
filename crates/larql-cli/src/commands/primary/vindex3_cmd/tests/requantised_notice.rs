//! A run that makes its own representation says so.

use super::super::prepare::requantised_notice;

#[test]
fn a_run_served_wholly_from_a_compiled_pack_says_nothing() {
    assert_eq!(requantised_notice("NVFP4", 0), None);
}

#[test]
fn a_run_that_converts_at_load_names_the_format_and_the_count() {
    let notice = requantised_notice("NVFP4", 3).expect("a conversion is reported");
    assert!(notice.contains("3 tensor(s)"), "{notice}");
    assert!(notice.contains("NVFP4"), "{notice}");
    assert!(notice.contains("--backend production"), "{notice}");
}
