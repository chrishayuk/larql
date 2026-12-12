//! What this build and machine bring to a CPU result, beyond the code.

/// The BLAS that `ndarray`'s products go to, as `Cargo.toml` links it for
/// each platform. Two of them round differently for the same inputs.
#[cfg(target_os = "macos")]
const BLAS: &str = "accelerate";
#[cfg(any(target_os = "linux", target_os = "freebsd"))]
const BLAS: &str = "openblas-system";
#[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "freebsd")))]
const BLAS: &str = "none";

/// The platform, its BLAS and the CPU features the kernels choose between.
///
/// The version of a system BLAS is not here: it is the machine's, not this
/// build's, and an upgrade can move a result without moving this. So two
/// machines with equal values run the same kernels, and that alone does not
/// say they produce the same bits.
pub fn host_arithmetic() -> String {
    format!(
        "{}-{} blas={BLAS} simd={}",
        std::env::consts::ARCH,
        std::env::consts::OS,
        simd()
    )
}

#[cfg(target_arch = "aarch64")]
fn simd() -> &'static str {
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        "neon+dotprod"
    } else {
        "neon"
    }
}

#[cfg(target_arch = "x86_64")]
fn simd() -> &'static str {
    if std::is_x86_feature_detected!("avx2") {
        "avx2"
    } else {
        "baseline"
    }
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
fn simd() -> &'static str {
    "baseline"
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_host_is_named_by_platform_blas_and_features() {
        let host = host_arithmetic();
        assert!(host.starts_with(std::env::consts::ARCH), "{host}");
        for part in [std::env::consts::OS, BLAS, simd()] {
            assert!(host.contains(part), "{host} does not name {part}");
        }
    }
}
