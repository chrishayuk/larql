fn main() {
    // Cargo's TARGET describes the binary being tested even when its build
    // script runs on a different host. Runtime env vars and directory names
    // cannot reliably recover it (custom target directories are allowed).
    let target = std::env::var("TARGET").expect("Cargo supplies TARGET");
    println!("cargo:rustc-env=LARQL_TEST_TARGET={target}");
    // The target `larql doctor` reports the binary was built for.
    println!("cargo:rustc-env=LARQL_BUILD_TARGET={target}");
    // `larql --version`: the package version, the commit the build DECLARED in LARQL_BUILD_COMMIT (never
    // read from the working tree, which may not match what was compiled), and the target. A run that pins
    // its binary records this line.
    let commit = std::env::var("LARQL_BUILD_COMMIT")
        .ok()
        .map(|c| c.trim().to_string())
        .filter(|c| !c.is_empty())
        .unwrap_or_else(|| "undeclared".to_string());
    let version = std::env::var("CARGO_PKG_VERSION").expect("Cargo supplies CARGO_PKG_VERSION");
    println!("cargo:rustc-env=LARQL_VERSION_LINE={version} (commit {commit}, {target})");
    println!("cargo:rerun-if-env-changed=LARQL_BUILD_COMMIT");
    println!("cargo:rerun-if-changed=build.rs");
}
