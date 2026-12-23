//! Where the real-model tests find their vindexes.
//!
//! The path always comes from an environment variable and is required: these
//! tests are `#[ignore]`d, so one that runs was asked for, and passing without
//! a model would report a check that never happened.

// Each test binary compiles this module and uses the lookup it needs.
#![allow(dead_code)]

use std::path::PathBuf;

/// The vindex directory `var` names. Fails when it is unset or not there.
pub fn vindex_from_env(var: &str) -> PathBuf {
    let path = std::env::var_os(var)
        .map(PathBuf::from)
        .unwrap_or_else(|| panic!("set {var} to the vindex directory this test needs"));
    assert!(path.is_dir(), "{var}={} is not a directory", path.display());
    path
}

/// The vindex for one named model, from `LARQL_VINDEX_<NAME>` with the name in
/// upper case and every other character an underscore.
pub fn named_vindex(name: &str) -> PathBuf {
    let suffix: String = name
        .chars()
        .map(|c| match c.is_ascii_alphanumeric() {
            true => c.to_ascii_uppercase(),
            false => '_',
        })
        .collect();
    vindex_from_env(&format!("LARQL_VINDEX_{suffix}"))
}
