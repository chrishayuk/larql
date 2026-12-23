//! HuggingFace path tests

#[test]
fn hf_path_detection() {
    assert!(larql_vindex::is_hf_path(
        "hf://chrishayuk/gemma-3-4b-it-vindex"
    ));
    assert!(larql_vindex::is_hf_path("hf://user/repo@v2.0"));
    assert!(!larql_vindex::is_hf_path("./local.vindex"));
    assert!(!larql_vindex::is_hf_path("/absolute/path"));
    assert!(!larql_vindex::is_hf_path("google/gemma-3-4b-it"));
}

#[test]
fn hf_path_with_revision() {
    let path = "hf://chrishayuk/gemma-3-4b-it-vindex@v2.0";
    assert!(larql_vindex::is_hf_path(path));
    let stripped = path.strip_prefix("hf://").unwrap();
    let (repo, rev) = stripped.split_once('@').unwrap();
    assert_eq!(repo, "chrishayuk/gemma-3-4b-it-vindex");
    assert_eq!(rev, "v2.0");
}

#[test]
fn hf_resolve_invalid_path_fails() {
    // Non-hf:// path should fail
    let result = larql_vindex::resolve_hf_vindex("./not-an-hf-path");
    assert!(result.is_err());
}
