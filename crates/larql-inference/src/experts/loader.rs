//! Compiling expert modules and running them inside limits.
//!
//! Nothing here reads precompiled code from disk. A serialized module is
//! native code that wasmtime runs without checking, so a `.cwasm` file that
//! came with an expert directory would run outside the sandbox.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Mutex, OnceLock};

use wasmtime::{Config, Engine, Instance, Linker, Module, Store, StoreLimits, StoreLimitsBuilder};
use wasmtime_wasi::preview1::{self, WasiP1Ctx};

/// Most linear memory one expert may hold. The shipped ones use a few MiB.
const MAX_MEMORY_BYTES: usize = 64 << 20;

/// Most work one call may do, in wasmtime fuel (about one unit per
/// instruction): around a second. The model chooses the arguments, so a call
/// has to end whatever they are.
const FUEL_PER_CALL: u64 = 1_000_000_000;

/// Per-instance store data: the WASI preview1 context and the memory bound.
pub struct ExpertStore {
    pub wasi: WasiP1Ctx,
    limits: StoreLimits,
}

/// Modules this process has compiled, by the bytes they were compiled from.
/// Compiling is the slow part of loading an expert, and every registry loads
/// the same few.
static COMPILED: OnceLock<Mutex<HashMap<Vec<u8>, Module>>> = OnceLock::new();

/// The engine every registry shares, whose modules can be held to
/// [`FUEL_PER_CALL`]. A module runs only on the engine it was compiled for.
pub(super) fn engine() -> anyhow::Result<Engine> {
    static ENGINE: OnceLock<Engine> = OnceLock::new();
    if let Some(engine) = ENGINE.get() {
        return Ok(engine.clone());
    }
    let engine = Engine::new(Config::new().consume_fuel(true))?;
    Ok(ENGINE.get_or_init(|| engine).clone())
}

/// Compile a WASM expert's `Module` without instantiating it. Instantiation is
/// deferred until the first `call()` so the registry does not pay ~1 MiB of
/// linear memory per expert at startup.
pub fn load_module(engine: &Engine, path: &Path) -> anyhow::Result<Module> {
    let bytes = std::fs::read(path)?;
    // The lock is held while compiling, so two registries loading at once do
    // not compile the same module twice. Nothing is half-written in the map
    // after a panic.
    let mut compiled = COMPILED
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    if let Some(module) = compiled.get(&bytes) {
        if Engine::same(engine, module.engine()) {
            return Ok(module.clone());
        }
    }
    let module = Module::new(engine, &bytes)?;
    compiled.insert(bytes, module.clone());
    Ok(module)
}

/// Give `store` the fuel for one call.
pub(super) fn refuel(store: &mut Store<ExpertStore>) -> anyhow::Result<()> {
    store.set_fuel(FUEL_PER_CALL)
}

/// Instantiate a previously loaded `Module` with a fresh WASI context, under
/// the memory bound and with fuel for one call. Refused when `engine` does not
/// count fuel: the module would run unbounded.
pub fn instantiate(
    engine: &Engine,
    module: &Module,
) -> anyhow::Result<(Store<ExpertStore>, Instance)> {
    let wasi = wasmtime_wasi::WasiCtxBuilder::new()
        .inherit_stderr()
        .build_p1();
    let limits = StoreLimitsBuilder::new()
        .memory_size(MAX_MEMORY_BYTES)
        .build();
    let mut store = Store::new(engine, ExpertStore { wasi, limits });
    store.limiter(|s| &mut s.limits);
    refuel(&mut store)?;

    let mut linker: Linker<ExpertStore> = Linker::new(engine);
    preview1::add_to_linker_sync(&mut linker, |s: &mut ExpertStore| &mut s.wasi)?;

    let instance = linker.instantiate(&mut store, module)?;
    Ok((store, instance))
}

/// Compile and instantiate a WASM expert in one step — kept for callers that
/// want the historical semantics (e.g. tests that need immediate metadata
/// without touching the registry layer). `engine` must count fuel; see
/// [`instantiate`].
pub fn load_expert(engine: &Engine, path: &Path) -> anyhow::Result<(Store<ExpertStore>, Instance)> {
    let module = load_module(engine, path)?;
    instantiate(engine, &module)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Minimal valid WASM module — 8-byte magic + version header.
    const MINIMAL_WASM: &[u8] = &[0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];

    /// `(func (export "spin") (loop (br 0)))` and
    /// `(memory (export "memory") 1)`, `(func (export "grow") (result i32)
    /// (memory.grow (i32.const 2048)))`: a call that never ends and one that
    /// asks for 128 MiB.
    const HOSTILE_WASM: &[u8] = &[
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // header
        0x01, 0x08, 0x02, 0x60, 0x00, 0x00, 0x60, 0x00, 0x01, 0x7f, // types
        0x03, 0x03, 0x02, 0x00, 0x01, // functions
        0x05, 0x03, 0x01, 0x00, 0x01, // memory, one page
        0x07, 0x18, 0x03, // exports
        0x04, b's', b'p', b'i', b'n', 0x00, 0x00, //
        0x04, b'g', b'r', b'o', b'w', 0x00, 0x01, //
        0x06, b'm', b'e', b'm', b'o', b'r', b'y', 0x02, 0x00, //
        0x0a, 0x11, 0x02, // code
        0x07, 0x00, 0x03, 0x40, 0x0c, 0x00, 0x0b, 0x0b, //
        0x07, 0x00, 0x41, 0x80, 0x10, 0x40, 0x00, 0x0b,
    ];

    fn module_file(bytes: &[u8]) -> (tempfile::TempDir, std::path::PathBuf) {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("expert.wasm");
        std::fs::write(&path, bytes).expect("write wasm");
        (dir, path)
    }

    /// A precompiled module from elsewhere is native code: it must be neither
    /// run nor produced.
    #[test]
    fn a_precompiled_file_beside_the_module_is_not_loaded() {
        let engine = engine().expect("engine");
        let (_dir, path) = module_file(MINIMAL_WASM);
        let planted = path.with_extension("cwasm");
        let other = Module::new(&engine, HOSTILE_WASM).expect("compile");
        std::fs::write(&planted, other.serialize().expect("serialize")).expect("write");

        let module = load_module(&engine, &path).expect("compile from source");
        assert_eq!(module.exports().count(), 0, "the planted module was loaded");

        std::fs::remove_file(&planted).expect("remove");
        load_module(&engine, &path).expect("compile");
        assert!(!planted.exists());
    }

    /// The bytes decide, not the path: a replaced file is compiled again.
    #[test]
    fn a_module_is_compiled_once_per_content() {
        let engine = engine().expect("engine");
        let (_dir, path) = module_file(HOSTILE_WASM);
        let first = load_module(&engine, &path).expect("compile");
        let again = load_module(&engine, &path).expect("reuse");
        assert_eq!(first.text().as_ptr(), again.text().as_ptr());

        std::fs::write(&path, MINIMAL_WASM).expect("replace");
        let replaced = load_module(&engine, &path).expect("compile");
        assert_eq!(replaced.exports().count(), 0);
    }

    #[test]
    fn a_call_that_never_ends_runs_out_of_fuel() {
        let (_dir, path) = module_file(HOSTILE_WASM);
        let (mut store, instance) = load_expert(&engine().expect("engine"), &path).expect("load");
        store.set_fuel(10_000).expect("fuel is counted");
        let spin = instance
            .get_typed_func::<(), ()>(&mut store, "spin")
            .expect("export");
        let error = spin.call(&mut store, ()).expect_err("it never returns");
        assert_eq!(
            error.downcast_ref::<wasmtime::Trap>(),
            Some(&wasmtime::Trap::OutOfFuel)
        );
    }

    #[test]
    fn an_expert_cannot_grow_past_the_memory_bound() {
        let (_dir, path) = module_file(HOSTILE_WASM);
        let (mut store, instance) = load_expert(&engine().expect("engine"), &path).expect("load");
        let grow = instance
            .get_typed_func::<(), i32>(&mut store, "grow")
            .expect("export");
        assert_eq!(grow.call(&mut store, ()).expect("returns"), -1);
    }

    #[test]
    fn an_engine_that_does_not_count_fuel_is_refused() {
        let (_dir, path) = module_file(MINIMAL_WASM);
        assert!(load_expert(&Engine::default(), &path).is_err());
    }

    /// A guest may return any pointer.
    #[test]
    fn a_result_pointer_outside_memory_is_an_error() {
        let (_dir, path) = module_file(HOSTILE_WASM);
        let (mut store, instance) = load_expert(&engine().expect("engine"), &path).expect("load");
        let read = super::super::caller::read_cstring(&mut store, &instance, u32::MAX);
        assert!(read.is_err());
    }
}
