//! `larql run <container> [prompt]` — a VINDEX3 container executes its
//! own program, text in and text out.
//!
//! The container carries its tokenizer (the capability snapshot puts it
//! there at encode), so this arm has the exact shape of the BitNet one
//! beside it in `run_cmd`: load the tokenizer, encode the prompt, decode
//! greedily, stream the decoded text. Everything between encode and
//! decode belongs to `vindex3_cmd` — the container is prepared by the
//! one authority on preparing containers and executed by the same
//! interpreter `larql vindex3 exec` reports on — so an id produced here
//! is the id that verb would produce for the same ids in. `--emit-ids`
//! prints both sides, which makes a run an oracle for it.
//!
//! The text goes through the chat template the container carries — on a
//! one-shot prompt and on every chat turn, with the conversation's history
//! re-rendered each turn — unless `--raw` asks for a plain completion
//! ([`conversation`] owns that choice). What this arm does *not* do is as
//! deliberate as what it does. No sampler: greedy, so a run doubles as a
//! fixture. And no flag it cannot honour is accepted silently. Scoped image inputs, exact state providers and CPU layer
//! workers compose with the interpreter; unsupported engine flags refuse.
//!
//! Weights are loaded once, at model lifetime; every prompt — the one on
//! the command line, or each line of the chat loop — gets a brand-new
//! continuation state over them. A chat turn reaches the next only as
//! text, through the re-rendered history, never as carried state.
//!
//! The model is named by the container. `index.model` is the identity
//! authority; the directory name is an explicit fallback for a container
//! encoded nameless, and [`resolved_display_name`] is the only place
//! that fallback is decided — the banner and the verbose report both
//! read it, so neither can grow a second derivation.

use std::io::{self, BufRead, Write};
use std::path::Path;
use std::time::Instant;

use larql_inference::layer_graph::generate::{Detokenizer, EosConfig};
use larql_inference::vindex3::OpenedComponent;
use larql_vindex::format::filenames::TOKENIZER_JSON;
use larql_vindex::format::generation::{detect_generation, ContainerGeneration};
use larql_vindex::format::vindex3::opplan::exec::backend::PlanBackend;
use larql_vindex::format::vindex3::opplan::exec::continuation_registry::ContinuationRegistry;
use larql_vindex::format::vindex3::opplan::exec::decode::DecodeSession;
use larql_vindex::format::vindex3::opplan::exec::operands::OperandStore;
use larql_vindex::format::vindex3::opplan::exec::prepared::{ExecutionSlice, PreparedOperands};
use larql_vindex::format::vindex3::opplan::ComponentOpPlan;
use larql_vindex::tokenizers::Tokenizer;

use super::continuation::{select_in, ContinuationChoice};
use super::run_cmd::{KvCacheKind, RunArgs};
use super::vindex3_cmd::decode::{greedy_decode, DecodeReport, Flow};
use super::vindex3_cmd::plugins::Plugins;
use super::vindex3_cmd::prepare::{
    default_representation_source, prepare, with_plan_backend, BackendVisitor, DEFAULT_COMPONENT,
    ENGINE_PREFIX,
};
use super::vindex3_cmd::ExecBackend;

mod conversation;
mod inputs;
#[cfg(test)]
mod tests;

use conversation::Conversation;

type BoxErr = Box<dyn std::error::Error>;

/// The argmax alone — `--top`'s default, and the only prediction width
/// this arm produces.
const SINGLE_PREDICTION: usize = 1;

/// The chat loop's prompt, written to the status stream so stdout stays
/// the model's.
const CHAT_PROMPT: &str = "> ";

/// What a container that declares no name is called, when even its
/// directory has no printable name.
const NAMELESS_CONTAINER: &str = "container";

/// The name a run shows for its model.
///
/// The container's own declaration (`index.model`) is the identity
/// authority and wins whenever it is non-empty. The directory name is
/// the explicit fallback for a container encoded nameless — the only
/// path on which filesystem identity may ever be shown as the model's.
pub(super) fn resolved_display_name(declared: &str, container: &Path) -> String {
    if !declared.is_empty() {
        return declared.to_string();
    }
    container
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(NAMELESS_CONTAINER)
        .to_string()
}

/// Whether `dir` is a VINDEX3 container.
///
/// Anything that is not — a VINDEX2 vindex, a checkpoint directory, an
/// unreadable index — answers `false`, so the dense path, which owns
/// those errors, is the one to raise them.
pub(crate) fn is_vindex3_container(dir: &Path) -> bool {
    matches!(detect_generation(dir), Ok(ContainerGeneration::V3))
}

/// Serve a VINDEX3 container: one prompt to stdout, or the chat loop.
pub fn run(container: &Path, args: &RunArgs) -> Result<(), BoxErr> {
    run_to(
        container,
        args,
        &mut io::stdin().lock(),
        &mut io::stdout().lock(),
        &mut io::stderr(),
    )
}

/// [`run`] with its streams injected — the chat loop reads `input`,
/// every generated character goes to `out`, and everything that is
/// *about* the run (banner, prompt, ids, timings, errors) goes to
/// `status`, which is stderr in the binary.
pub(super) fn run_to(
    container: &Path,
    args: &RunArgs,
    input: &mut dyn BufRead,
    out: &mut dyn Write,
    status: &mut dyn Write,
) -> Result<(), BoxErr> {
    refuse_inapplicable_flags(args)?;
    if !args.no_verify {
        check_payloads(container, status)?;
    }
    let Some(path) = &args.v3_profile else {
        return run_inner(container, args, input, out, status);
    };
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)?;
    let capture = larql_inference::vindex3::dense_ffn::profile::Capture::start()?;
    let result = run_inner(container, args, input, out, status);
    let rows = capture.finish();
    let routed = rows
        .iter()
        .flat_map(|r| &r.provider_calls)
        .any(|c| c["kind"] == "routed_ffn");
    serde_json::to_writer(
        &mut file,
        &serde_json::json!({
            "schema": "larql.v3.position-profile.v1",
            "artifact": container,
            "placement": if args.v3_ffn_shards.is_empty() { "local" } else if routed { "remote-routed-experts" } else { "remote-dense-ffn" },
            "complete": result.is_ok(),
            "ffn_wire": (!args.v3_ffn_shards.is_empty()).then_some(args.v3_ffn_wire.as_deref().unwrap_or("binary")),
            "positions": rows.len(),
            "units": "nanoseconds; body bytes exclude HTTP/TLS headers",
        }),
    )?;
    writeln!(file)?;
    for row in rows {
        serde_json::to_writer(&mut file, &row)?;
        writeln!(file)?;
    }
    result
}

/// Bytes in the decimal gigabyte the other reports print.
const BYTES_PER_GB: f64 = 1e9;

/// Refuse a container whose segments are not the ones its index names.
/// Said before it starts, because on a large model it is a long read.
fn check_payloads(container: &Path, status: &mut dyn Write) -> Result<(), BoxErr> {
    larql_vindex::format::huggingface::check_local_payloads(container, &mut |bytes| {
        // A status line that cannot be written is no reason not to check.
        let _ = writeln!(
            status,
            "{ENGINE_PREFIX} checking {:.2} GB against its index, once unless a file changes \
             (--no-verify skips this)",
            bytes as f64 / BYTES_PER_GB
        );
    })?;
    Ok(())
}

fn run_inner(
    container: &Path,
    args: &RunArgs,
    input: &mut dyn BufRead,
    out: &mut dyn Write,
    status: &mut dyn Write,
) -> Result<(), BoxErr> {
    let backend = select_backend(args.metal)?;
    let tokenizer_path = container.join(TOKENIZER_JSON);
    if !tokenizer_path.is_file() {
        return Err(format!(
            "{} carries no {TOKENIZER_JSON}: it was encoded from a checkpoint without one, so \
             text cannot be tokenised here (`larql vindex3 exec --tokens` runs it from ids)",
            container.display()
        )
        .into());
    }
    let tokenizer = Tokenizer::from_file(&tokenizer_path)
        .map_err(|e| format!("load {}: {e}", tokenizer_path.display()))?;
    let eos = EosConfig::from_vindex_dir(container);
    let plugins = Plugins::load(&args.plugin)?;
    let prepared = prepare(
        container,
        DEFAULT_COMPONENT,
        backend,
        default_representation_source(backend),
        &plugins,
    )?;
    with_plan_backend(
        backend,
        &plugins,
        Runner {
            container,
            args,
            continuations: &plugins.continuations,
            prepared: &prepared,
            tokenizer: &tokenizer,
            eos: &eos,
            input,
            out,
            status,
        },
    )
}

/// The dense path's flags this arm cannot honour, refused by name.
///
/// The container's own program runs through the VINDEX3 interpreter with
/// its own continuation state. Only explicitly integrated providers and
/// input/distribution protocols are accepted; other engine flags refuse.
fn refuse_inapplicable_flags(args: &RunArgs) -> Result<(), BoxErr> {
    if args.v3_profile.is_some()
        && (args.prompt.is_none()
            || args.metal
            || args.continuation.is_some()
            || !args.v3_shards.is_empty()
            || args.kv_cache != KvCacheKind::Standard
            || args
                .engine
                .as_deref()
                .is_some_and(|e| !matches!(e, "row" | "standard")))
    {
        return Err("--v3-profile requires a prompt and CPU row/standard KV; layer replay, Metal and explicit --continuation are not covered".into());
    }

    if args.v3_shard_token_env.is_some()
        && args.v3_shards.is_empty()
        && args.v3_ffn_shards.is_empty()
    {
        return Err("--v3-shard-token-env requires --v3-shards or --v3-ffn-shards".into());
    }
    if !args.v3_ffn_shards.is_empty()
        && (args.metal
            || args.engine.is_some()
            || args.continuation.is_some()
            || args.kv_cache != KvCacheKind::Standard
            || !args.v3_shards.is_empty())
    {
        return Err("--v3-ffn-shards uses CPU with local row KV; do not combine with --metal, --engine, --continuation, --kv-cache or --v3-shards".into());
    }
    if !args.v3_shards.is_empty()
        && (args.metal
            || args.engine.is_some()
            || args.continuation.is_some()
            || args.kv_cache != KvCacheKind::Standard)
    {
        return Err("--v3-shards uses CPU stateless prefix replay; do not combine with --metal, --engine, --continuation or --kv-cache".into());
    }
    if args.continuation.is_none() && !args.continuation_options.is_empty() {
        return Err(
            "--continuation-option needs --continuation to name the provider it configures".into(),
        );
    }
    if args.mm_weights.is_some() && args.image.is_empty() {
        return Err("--mm-weights requires --image".into());
    }
    if args.kv_cache == KvCacheKind::None
        && args
            .engine
            .as_deref()
            .is_some_and(|e| e != crate::commands::primary::continuation::REPLAY_ENGINE)
    {
        return Err("--kv-cache none conflicts with the selected --engine".into());
    }
    let set: Vec<&str> = [
        ("--top", args.top != SINGLE_PREDICTION),
        ("--context-window", args.context_window != 0),
        ("--kv-cache", args.kv_cache == KvCacheKind::MarkovBounded),
        (
            "--engine",
            args.engine
                .as_deref()
                .is_some_and(|s| !crate::commands::primary::continuation::is_known_engine(s)),
        ),
        ("--ffn", args.ffn.is_some()),
        ("--routed-from", args.routed_from.is_some()),
        ("--experts", args.experts),
        ("--experts-dir", args.experts_dir.is_some()),
        ("--ops", !args.ops.is_empty()),
        ("--constrained", args.constrained),
        ("--moe-shards", args.moe_shards.is_some()),
        ("--moe-units-manifest", args.moe_units_manifest.is_some()),
    ]
    .into_iter()
    .filter_map(|(flag, given)| given.then_some(flag))
    .collect();
    if set.is_empty() {
        return Ok(());
    }
    Err(format!(
        "a VINDEX3 container runs its own program through the VINDEX3 interpreter; these \
         flags describe the dense VINDEX2 engine and are not honoured here: {}",
        set.join(", ")
    )
    .into())
}

/// `--metal` names the Metal realisation; otherwise the `larql-compute`
/// CPU kernels. Split into two whole definitions rather than a `cfg`
/// block inside one, for the reason `run_cmd::generate_routed_metal`
/// documents: the `gpu` feature compiles everywhere, the Metal crate
/// only on macOS, and Cargo cannot express the conjunction.
#[cfg(all(feature = "gpu", target_os = "macos"))]
fn select_backend(metal: bool) -> Result<ExecBackend, BoxErr> {
    Ok(if metal {
        ExecBackend::Metal
    } else {
        ExecBackend::Production
    })
}

#[cfg(not(all(feature = "gpu", target_os = "macos")))]
fn select_backend(metal: bool) -> Result<ExecBackend, BoxErr> {
    if metal {
        return Err("--metal needs the `gpu` feature on macOS; this build has neither".into());
    }
    Ok(ExecBackend::Production)
}

/// The run, once the backend is a concrete type.
struct Runner<'a> {
    container: &'a Path,
    args: &'a RunArgs,
    /// The shipped continuation providers plus any `--plugin` loaded.
    continuations: &'a ContinuationRegistry,
    prepared: &'a OpenedComponent,
    tokenizer: &'a Tokenizer,
    eos: &'a EosConfig,
    input: &'a mut dyn BufRead,
    out: &'a mut dyn Write,
    status: &'a mut dyn Write,
}

impl BackendVisitor for Runner<'_> {
    type Out = ();

    fn visit<B: PlanBackend>(self, backend: &B) -> Result<(), BoxErr> {
        let loading = Instant::now();
        // The expensive, immutable half — once, for every prompt.
        let routed = self
            .prepared
            .plan
            .layers
            .iter()
            .any(|l| l.ffn.as_ref().and_then(|f| f.routed()).is_some());
        let ops = if !self.args.v3_ffn_shards.is_empty() && routed {
            if self
                .args
                .v3_ffn_wire
                .as_deref()
                .is_some_and(|w| w != "binary")
            {
                return Err("routed expert placement currently requires binary HTTP".into());
            }
            let token = self
                .args
                .v3_shard_token_env
                .as_deref()
                .map(std::env::var)
                .transpose()?;
            let transport = larql_router::vindex3_experts::HttpExpertShards::connect(
                &self.args.v3_ffn_shards,
                token.as_deref(),
            )?;
            larql_inference::vindex3::routed_experts::prepare_coordinator(
                self.container,
                &self.prepared.plan,
                (&self.prepared.store).into(),
                backend,
                transport,
            )?
        } else if !self.args.v3_ffn_shards.is_empty() {
            let token = self
                .args
                .v3_shard_token_env
                .as_deref()
                .map(std::env::var)
                .transpose()?;
            let connect = if self.args.v3_ffn_wire.as_deref() == Some("json") {
                larql_router::vindex3_ffn::HttpFfnShards::connect
            } else if self.args.v3_ffn_wire.as_deref() == Some("stream") {
                larql_router::vindex3_ffn::HttpFfnShards::connect_stream
            } else {
                larql_router::vindex3_ffn::HttpFfnShards::connect_binary
            };
            let transport = connect(&self.args.v3_ffn_shards, token.as_deref())?;
            larql_inference::vindex3::dense_ffn::prepare_coordinator(
                self.container,
                &self.prepared.plan,
                (&self.prepared.store).into(),
                backend,
                transport,
            )?
        } else {
            PreparedOperands::load(
                &self.prepared.plan,
                &self.prepared.store,
                backend,
                if self.args.v3_shards.is_empty() {
                    ExecutionSlice::Full
                } else {
                    ExecutionSlice::Endpoints
                },
            )?
        };
        let engine = format!("{ENGINE_PREFIX}-{}", backend.name());
        let identity = resolved_display_name(&self.prepared.model_name, self.container);
        if self.args.verbose {
            writeln!(
                self.status,
                "[{engine}] {identity} ({}): weights resident in {:.1} s",
                self.prepared.family,
                loading.elapsed().as_secs_f64()
            )?;
        }
        let model = ResidentModel {
            container: self.container,
            family: &self.prepared.family,
            plan: &self.prepared.plan,
            ops: &ops,
            store: &self.prepared.store,
            backend,
            tokenizer: self.tokenizer,
            eos: self.eos,
            engine: &engine,
            args: self.args,
            continuations: self.continuations,
        };
        // Images splice positions into the prompt's ids, which the template
        // path does not cover yet; such a run stays raw, as the VINDEX2
        // image path does.
        let raw = self.args.raw || !self.args.image.is_empty();
        let mut conversation = Conversation::new(self.container, &self.prepared.family, raw);
        if let Some(prompt) = self.args.prompt.as_deref() {
            return model
                .answer(&mut conversation, prompt, self.out, self.status)
                .map(drop);
        }
        chat_loop(
            &identity,
            &model,
            &mut conversation,
            self.input,
            self.out,
            self.status,
        )
    }
}

/// One loaded model, ready to answer any number of prompts.
struct ResidentModel<'a, B: PlanBackend> {
    container: &'a Path,
    family: &'a str,
    plan: &'a ComponentOpPlan,
    ops: &'a PreparedOperands,
    /// The base operands `ops` was prepared from. A distributed coordinator
    /// selects each remote slice's pins from it, to derive the execution
    /// identity a shard must present (RESIDUAL-BUS-2 I3).
    store: &'a OperandStore,
    backend: &'a B,
    tokenizer: &'a Tokenizer,
    eos: &'a EosConfig,
    engine: &'a str,
    args: &'a RunArgs,
    continuations: &'a ContinuationRegistry,
}

impl<B: PlanBackend> ResidentModel<'_, B> {
    /// What this run's command line asked of continuation.
    fn continuation_choice(&self) -> ContinuationChoice<'_> {
        ContinuationChoice {
            engine: self.args.engine.as_deref(),
            identity: self.args.continuation.as_deref(),
            options: &self.args.continuation_options,
        }
    }
}

impl<B: PlanBackend> ResidentModel<'_, B> {
    /// The model's reply to `user` in `conversation`: render, generate,
    /// and record the reply as the conversation's next turn.
    fn answer(
        &self,
        conversation: &mut Conversation<'_>,
        user: &str,
        out: &mut dyn Write,
        status: &mut dyn Write,
    ) -> Result<String, BoxErr> {
        let prompt = conversation.prompt(self.tokenizer, user, status)?;
        if self.args.verbose {
            let shape = if prompt.templated {
                "chat template"
            } else {
                "raw"
            };
            writeln!(status, "[{}] prompt: {shape}", self.engine)?;
        }
        let emitted = self.generate(&prompt.ids, out, status)?;
        // The reply joins the history decoded from its ids in one piece:
        // the streamed deltas can hold a replacement character where a
        // multi-byte character was cut by the stop.
        let reply = self
            .tokenizer
            .decode(&emitted, true)
            .map_err(|e| format!("decode reply: {e}"))?;
        conversation.record_reply(&reply);
        Ok(reply)
    }

    /// Decode up to `--max-tokens` greedily after `ids`, and stream the
    /// text to `out` as it is produced. Ends at the first EOS. Returns
    /// the ids written out (the halting EOS excluded).
    fn generate(
        &self,
        ids: &[u32],
        out: &mut dyn Write,
        status: &mut dyn Write,
    ) -> Result<Vec<u32>, BoxErr> {
        if !self.args.v3_ffn_shards.is_empty()
            || !self.args.v3_shards.is_empty()
            || self.args.engine.is_some()
            || self.args.continuation.is_some()
            || self.args.kv_cache == KvCacheKind::None
            || !self.args.image.is_empty()
        {
            return inputs::generate(self, ids, out, status);
        }
        // A brand-new continuation state per prompt. Not a reset — a
        // replacement, so there is nothing that *could* carry over.
        let continuation = select_in(self.continuations, self.plan, &self.continuation_choice())?;
        let mut kv = continuation.build();
        let mut session =
            DecodeSession::over_prepared(self.plan, self.ops, self.backend, &mut *kv)?;
        let mut detok = Detokenizer::new(self.tokenizer);
        detok.seed(ids);
        let mut emitted = Vec::new();
        let decoded = greedy_decode(&mut session, ids, self.args.max_tokens, &mut |id, _| {
            // An EOS id halts before it is decoded at all; a stop
            // string halts on its surface form, re-decoded with
            // specials kept when the clean delta is empty.
            if self.eos.eos_token_ids.contains(&id) {
                return Ok(Flow::Halt);
            }
            let delta = detok.push(id);
            if self.eos.is_eos_with_tokenizer(id, &delta, self.tokenizer) {
                return Ok(Flow::Halt);
            }
            out.write_all(delta.as_bytes())?;
            out.flush()?;
            emitted.push(id);
            Ok(Flow::Continue)
        })?;
        writeln!(out)?;
        if self.args.emit_ids {
            writeln!(status, "[{}] prompt ids: {:?}", self.engine, ids)?;
            writeln!(
                status,
                "[{}] generated ids: {:?}",
                self.engine, decoded.generated
            )?;
        }
        if self.args.verbose {
            writeln!(
                status,
                "[{}] continuation={}",
                self.engine,
                continuation.authority().identity
            )?;
            writeln!(
                status,
                "[{}] {} prompt tokens in {:.2} s, {} generated",
                self.engine,
                ids.len(),
                decoded.prompt_seconds,
                decoded.generated.len(),
            )?;
            if let Some(report) = DecodeReport::from_steps(&decoded.step_seconds) {
                writeln!(
                    status,
                    "[{}] decode {:.0} ms/token ({:.2} tok/s), steady {:.0} ms/token",
                    self.engine,
                    report.mean_seconds_per_token * 1e3,
                    report.mean_seconds_per_token.recip(),
                    report.steady_seconds_per_token * 1e3,
                )?;
            }
        }
        Ok(emitted)
    }
}

/// The chat loop: one line in, one reply out, until EOF. Each line is
/// the next user turn of `conversation`, so earlier turns are part of
/// every later prompt (when a template renders them).
fn chat_loop<B: PlanBackend>(
    identity: &str,
    model: &ResidentModel<'_, B>,
    conversation: &mut Conversation<'_>,
    input: &mut dyn BufRead,
    out: &mut dyn Write,
    status: &mut dyn Write,
) -> Result<(), BoxErr> {
    writeln!(
        status,
        "larql chat ({}) — {identity} (Ctrl-D to exit)",
        model.engine
    )?;
    loop {
        write!(status, "{CHAT_PROMPT}")?;
        status.flush()?;
        let mut line = String::new();
        match input.read_line(&mut line) {
            Ok(0) => {
                writeln!(status)?;
                return Ok(());
            }
            Ok(_) => {}
            Err(e) => return Err(Box::new(e)),
        }
        let prompt = line.trim();
        if prompt.is_empty() {
            continue;
        }
        if let Err(e) = model.answer(conversation, prompt, out, status) {
            writeln!(status, "Error: {e}")?;
        }
    }
}
