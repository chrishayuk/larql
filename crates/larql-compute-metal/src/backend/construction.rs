//! Building a [`MetalBackend`], and saying why one could not be built.

use std::fmt;

use metal::{CompileOptions, Device, Library};

use super::MetalBackend;
use crate::options::BackendOptions;
use crate::shaders;

/// Why no [`MetalBackend`] was built.
///
/// A caller may fall back to the CPU quietly on [`NoDevice`](Self::NoDevice).
/// The other two are faults in this build: the host has a GPU that was meant
/// to be used, so falling back must be visible.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MetalInitError {
    /// The host has no Metal device.
    NoDevice,
    /// The shader library did not compile; carries the compiler's message.
    ShaderCompile(String),
    /// The library compiled, but a kernel is missing from it or its pipeline
    /// could not be created.
    Pipeline,
}

impl fmt::Display for MetalInitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoDevice => write!(f, "no Metal device on this host"),
            Self::ShaderCompile(e) => write!(f, "the Metal shader library did not compile: {e}"),
            Self::Pipeline => write!(
                f,
                "a Metal compute pipeline could not be created from the shader library"
            ),
        }
    }
}

impl std::error::Error for MetalInitError {}

impl MetalBackend {
    /// Create a Metal backend with default options derived from the
    /// process environment. Returns `None` if no backend could be built;
    /// [`try_new`](Self::try_new) says why.
    ///
    /// The historical env-driven defaults (`LARQL_Q4K_MATVEC_8SG`,
    /// `LARQL_Q6K_8SG`, `LARQL_FUSED_*`, etc.) keep working through
    /// [`BackendOptions::from_env`]. Callers that want explicit,
    /// shell-independent control should use
    /// [`with_options`](Self::with_options) instead.
    pub fn new() -> Option<Self> {
        Self::with_options(BackendOptions::from_env())
    }

    /// Create a Metal backend with explicit options. Returns `None` if no
    /// backend could be built, printing the reason unless it is simply that
    /// the host has no Metal device.
    pub fn with_options(backend_options: BackendOptions) -> Option<Self> {
        built_or_reported(Self::try_with_options(backend_options))
    }

    /// [`new`](Self::new), returning the reason on failure. For callers that
    /// were asked for Metal by name and must not substitute the CPU.
    pub fn try_new() -> Result<Self, MetalInitError> {
        Self::try_with_options(BackendOptions::from_env())
    }

    /// [`with_options`](Self::with_options), returning the reason on failure.
    pub fn try_with_options(backend_options: BackendOptions) -> Result<Self, MetalInitError> {
        // Backend construction is serialised process-wide.
        //
        // Building a backend compiles the entire shader library from source
        // (`new_library_with_source`) and then creates several dozen pipeline
        // state objects, all against the shared `system_default()` device.
        // Doing that from several threads at once intermittently yields a
        // backend whose pipelines compute garbage: `full_pipeline_q4` returned
        // an all-**NaN** hidden state in roughly one run in ten of
        // `test_metal_shaders`, which constructs 54 backends concurrently.
        // Serialising construction fixed it — 0 failures in 55 runs, against a
        // ~10 % per-run rate before (P(fluke) ≈ 0.003).
        //
        // Two hypotheses were tested and refuted first, so this is not a
        // guess at a symptom: zeroing every scratch buffer on hand-out did
        // **not** help (so it is not an uninitialised-memory read), and the
        // failure never reproduces under `--test-threads=1` (so it is not
        // input- or dimension-dependent).
        //
        // The cost is nil where it matters: production builds one backend per
        // process, and this is a cold path — the lock is uncontended outside
        // test binaries. It is deliberately held across the whole function
        // rather than just the library compile, because pipeline creation
        // shares the same device and narrowing it would be re-guessing at
        // which half is unsafe.
        static BUILD_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _build_guard = BUILD_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        let device = Device::system_default().ok_or(MetalInitError::NoDevice)?;
        let library = compile(&device, &shaders::all_shaders())?;
        Self::build(backend_options, device, library).ok_or(MetalInitError::Pipeline)
    }
}

/// Drop the reason a backend was not built, after printing it if it is a fault.
fn built_or_reported<T>(built: Result<T, MetalInitError>) -> Option<T> {
    built
        .map_err(|e| {
            if e != MetalInitError::NoDevice {
                eprintln!("[metal] {e}");
            }
        })
        .ok()
}

fn compile(device: &Device, source: &str) -> Result<Library, MetalInitError> {
    device
        .new_library_with_source(source, &CompileOptions::new())
        .map_err(MetalInitError::ShaderCompile)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn device() -> Device {
        Device::system_default().expect("a Metal device")
    }

    /// The two build faults are told apart from each other, and so from a
    /// host with no GPU. All three used to be the same `None`.
    #[test]
    fn a_failed_build_says_which_step_failed() {
        let error = compile(&device(), "kernel void broken(").expect_err("not a shader");
        assert!(matches!(error, MetalInitError::ShaderCompile(_)));
        assert!(error.to_string().contains("did not compile: "), "{error}");

        // Compiles, but holds none of the kernels the backend binds.
        let empty = compile(&device(), "").expect("an empty library is valid");
        assert!(MetalBackend::build(BackendOptions::from_env(), device(), empty).is_none());
        assert!(MetalInitError::Pipeline.to_string().contains("pipeline"));
        assert!(MetalInitError::NoDevice.to_string().contains("no Metal"));
    }

    #[test]
    fn the_option_constructors_have_no_backend_for_any_failure() {
        assert_eq!(built_or_reported(Ok(1)), Some(1));
        for error in [
            MetalInitError::NoDevice,
            MetalInitError::ShaderCompile("bad source".into()),
            MetalInitError::Pipeline,
        ] {
            assert_eq!(built_or_reported::<()>(Err(error)), None);
        }
    }

    #[test]
    fn a_working_host_builds_through_the_fallible_constructor() {
        assert_eq!(MetalBackend::try_new().map(|_| ()), Ok(()));
    }
}
