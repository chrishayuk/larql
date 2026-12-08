//! GW-BREADCRUMB-1 runner: the unmodified baseline, the identity
//! qualification and the sealed carrier transplants.
//!
//! `baseline` executes only unmodified prompts. `qualify` adds identity
//! replacements (a region's own carrier at its own address) and no transfer.
//! `transplant` arms donor carriers and refuses unless the protocol is sealed
//! to this executable. See `docs/gw-breadcrumb-1-protocol.md`. Paths in a
//! protocol are relative to the repository root, where the runner is started.
use std::collections::BTreeMap;
use std::error::Error;
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use larql_inference::vindex3::{CarrierWriteRecord, StepEvent, StepObserver, SublayerSite};
use larql_vindex::format::vindex3::inspect::inspect_container;
use larql_vindex::format::vindex3::opplan::exec::{
    decode::DecodeSession,
    intervene::{
        vector_sha256, Address, Firing, Intervention, InterventionKind, InterventionPlan,
        VectorProvenance,
    },
    intervene_heads::HeadInterventionPlan,
    kv::RowKvState,
    operands::OperandStore,
    prepared::{ExecutionSlice, PreparedOperands, SelectedOutputHead},
    production::ProductionBackend,
};
use larql_vindex::format::vindex3::opplan::{plan_component_ops, ComponentOpPlan};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

const SCHEMA: &str = "larql.gwbreadcrumb1.protocol.v1";
const MANIFEST_SCHEMA: &str = "larql.gwbreadcrumb1.manifest.v1";
const HIDDEN: usize = 2560;
const LAYERS: usize = 34;
/// The two positions an address can name, relative to a prompt of `n` tokens.
const SITES: [(&str, usize); 2] = [("is", 0), ("in", 2)];
/// Transfer arms: name, position name, donor role.
const TRANSFER: [(&str, &str, &str); 4] = [
    ("T-in", "in", "b"),
    ("K-in", "in", "c"),
    ("T-0", "is", "b"),
    ("K-0", "is", "c"),
];

/// A (layer, absolute position) whose FFN-output carrier is captured.
type Point = (usize, usize);

struct Protocol {
    layers: Vec<usize>,
    prefix: Vec<u32>,
    continuation: usize,
    free_after_prefix: usize,
    candidates: Vec<u32>,
    regions: Vec<Region>,
    targets: Vec<Target>,
}

struct Region {
    code: String,
    tokens: Vec<u32>,
}

struct Target {
    code: String,
    b: String,
    c: String,
    /// Tokens between " in" and the country in the target's baseline run.
    k: usize,
}

/// What one execution produced.
struct Run {
    /// The greedy tokens after the forced ones.
    continuation: Vec<u32>,
    /// One hash per greedy token: the full logits that chose it.
    logit_hashes: Vec<String>,
    /// The logits that chose the first greedy token, at the candidate tokens.
    first_logits: Vec<f32>,
    carriers: BTreeMap<Point, Vec<f32>>,
    firings: Vec<Firing>,
}

/// Captures the FFN-output carrier at each wanted (layer, position). Every
/// run, the unmodified ones included, executes under this observer.
struct Tap {
    wanted: Vec<Point>,
    got: BTreeMap<Point, Vec<f32>>,
    error: bool,
}

impl StepObserver for Tap {
    fn event(&mut self, _: StepEvent) {}
    fn carrier_write(&mut self, record: CarrierWriteRecord<'_>) {
        let point = (record.layer, record.position);
        if record.site == SublayerSite::Ffn && self.wanted.contains(&point) {
            // The address is the carrier before any layer scale; a second
            // write at one address would make "the carrier there" ambiguous.
            self.error |= self.got.contains_key(&point) || record.layer_scale.is_some();
            self.got.insert(point, record.after.to_vec());
        }
    }
}

fn sha(bytes: &[u8]) -> String {
    format!("sha256:{:x}", Sha256::digest(bytes))
}

fn file_sha(path: &Path) -> Result<String> {
    let mut file = File::open(path)?;
    let mut digest = Sha256::new();
    let mut block = vec![0_u8; 1024 * 1024];
    loop {
        let size = file.read(&mut block)?;
        if size == 0 {
            break;
        }
        digest.update(&block[..size]);
    }
    Ok(format!("sha256:{:x}", digest.finalize()))
}

fn logits_sha(logits: &[f32]) -> String {
    let mut digest = Sha256::new();
    for value in logits {
        digest.update(value.to_bits().to_le_bytes());
    }
    format!("sha256:{:x}", digest.finalize())
}

/// The greedy token: the largest logit, the lowest index on a tie. A
/// non-finite logit refuses.
fn argmax(logits: &[f32]) -> Result<u32> {
    if logits.is_empty() {
        return Err("empty logits".into());
    }
    let mut best = 0;
    for (index, value) in logits.iter().enumerate() {
        if !value.is_finite() {
            return Err("non-finite logit".into());
        }
        if *value > logits[best] {
            best = index;
        }
    }
    Ok(best as u32)
}

fn unsigned(value: &Value, what: &str) -> Result<usize> {
    Ok(value.as_u64().ok_or_else(|| format!("{what} absent"))? as usize)
}

fn tokens(value: &Value, what: &str) -> Result<Vec<u32>> {
    value
        .as_array()
        .ok_or_else(|| format!("{what} absent"))?
        .iter()
        .map(|v| unsigned(v, what).map(|t| t as u32))
        .collect()
}

fn text(value: &Value, what: &str) -> Result<String> {
    Ok(value
        .as_str()
        .ok_or_else(|| format!("{what} absent"))?
        .to_string())
}

fn parse_protocol(value: &Value) -> Result<Protocol> {
    if value["schema"] != SCHEMA {
        return Err("unknown protocol schema".into());
    }
    if value["address"]["site"] != "ffn" {
        return Err("the address must be an FFN site".into());
    }
    let layers: Vec<usize> = tokens(&value["address"]["layers"], "layers")?
        .into_iter()
        .map(|l| l as usize)
        .collect();
    if layers.is_empty() || layers.iter().any(|l| *l >= LAYERS) {
        return Err("a layer is outside the model".into());
    }
    let prefix = tokens(&value["prefix_token_ids"], "prefix")?;
    if prefix.len() != 2 {
        return Err("the prefix is two tokens".into());
    }
    let mut regions = Vec::new();
    for row in value["regions"].as_array().ok_or("regions absent")? {
        let region = Region {
            code: text(&row["code"], "region code")?,
            tokens: tokens(&row["token_ids"], "token ids")?,
        };
        if region.tokens.is_empty() {
            return Err("empty prompt".into());
        }
        regions.push(region);
    }
    let mut targets = Vec::new();
    for row in value["targets"].as_array().map(Vec::as_slice).unwrap_or(&[]) {
        let target = Target {
            code: text(&row["code"], "target code")?,
            b: text(&row["b"], "donor b")?,
            c: text(&row["c"], "donor c")?,
            k: unsigned(&row["k"], "path length")?,
        };
        if target.k == 0 {
            return Err("a target's country must come after at least one path token".into());
        }
        targets.push(target);
    }
    Ok(Protocol {
        layers,
        prefix,
        continuation: unsigned(&value["continuation_tokens"], "continuation length")?,
        free_after_prefix: unsigned(&value["free_tokens_after_prefix"], "free length")?,
        candidates: tokens(&value["candidate_token_ids"], "candidate tokens")?,
        regions,
        targets,
    })
}

/// The points captured in every run of a prompt of `n` tokens.
fn points(protocol: &Protocol, n: usize) -> Vec<Point> {
    let mut out = Vec::new();
    for &layer in &protocol.layers {
        for (_, offset) in SITES {
            out.push((layer, n - 1 + offset));
        }
    }
    out
}

/// The absolute position a site name denotes for a prompt of `n` tokens.
fn position(site: &str, n: usize) -> Result<usize> {
    SITES
        .iter()
        .find(|(name, _)| *name == site)
        .map(|(_, offset)| n - 1 + offset)
        .ok_or_else(|| "unknown site".into())
}

/// Teacher-force `forced`, then continue greedily for `greedy` tokens, under
/// `interventions`. A fresh cache every time.
#[allow(clippy::too_many_arguments)]
fn run(
    protocol: &Protocol,
    forced: &[u32],
    greedy: usize,
    wanted: Vec<Point>,
    interventions: &InterventionPlan,
    plan: &ComponentOpPlan,
    ops: &PreparedOperands,
    backend: &ProductionBackend,
) -> Result<Run> {
    if forced.is_empty() || greedy == 0 {
        return Err("a run forces at least one token and emits at least one".into());
    }
    let executed = forced.len() + greedy - 1;
    let mut tap = Tap {
        wanted: wanted.into_iter().filter(|p| p.1 < executed).collect(),
        got: BTreeMap::new(),
        error: false,
    };
    let mut kv = RowKvState::default();
    let mut session = DecodeSession::over_prepared(plan, ops, backend, &mut kv)?;
    let none = HeadInterventionPlan::none();
    let mut firings = Vec::new();
    let mut logits = None;
    for &token in forced {
        let out = session.step_intervened(token, &mut tap, interventions, &none)?;
        firings.extend(out.firings);
        logits = out.logits;
    }
    let mut continuation = Vec::with_capacity(greedy);
    let mut logit_hashes = Vec::with_capacity(greedy);
    let mut first_logits = Vec::new();
    for step in 0..greedy {
        let current = logits.take().ok_or("step returned no logits")?;
        if step == 0 {
            first_logits = protocol
                .candidates
                .iter()
                .map(|&t| {
                    current
                        .get(t as usize)
                        .copied()
                        .ok_or("candidate token off the vocabulary")
                })
                .collect::<std::result::Result<_, _>>()?;
        }
        let token = argmax(&current)?;
        logit_hashes.push(logits_sha(&current));
        continuation.push(token);
        if step + 1 < greedy {
            let out = session.step_intervened(token, &mut tap, interventions, &none)?;
            firings.extend(out.firings);
            logits = out.logits;
        }
    }
    if tap.error
        || tap.got.len() != tap.wanted.len()
        || tap.got.values().any(|c| c.len() != HIDDEN)
    {
        return Err("carrier capture failed".into());
    }
    Ok(Run {
        continuation,
        logit_hashes,
        first_logits,
        carriers: tap.got,
        firings,
    })
}

/// The unmodified run of a region: its prompt and the baseline continuation.
fn natural(
    protocol: &Protocol,
    region: &Region,
    plan: &ComponentOpPlan,
    ops: &PreparedOperands,
    backend: &ProductionBackend,
) -> Result<Run> {
    let out = run(
        protocol,
        &region.tokens,
        protocol.continuation,
        points(protocol, region.tokens.len()),
        &InterventionPlan::none(),
        plan,
        ops,
        backend,
    )?;
    if !out.firings.is_empty() {
        return Err("an unmodified run fired an intervention".into());
    }
    Ok(out)
}

fn replace(
    layer: usize,
    position: usize,
    vector: &[f32],
    source: &str,
) -> Result<InterventionPlan> {
    let address = Address::new(layer, SublayerSite::Ffn, [position])?;
    let provenance = VectorProvenance::Captured {
        run_id: source.to_string(),
        layer,
        site: SublayerSite::Ffn,
        position,
        sha256: vector_sha256(vector),
    };
    Ok(InterventionPlan::none().with(Intervention::replace(
        address,
        vector.to_vec(),
        provenance,
    )?)?)
}

/// The one firing an intervened run must report, and the vector that must
/// then be on the carrier at the address: a seam that fired without writing
/// would pass a count alone.
fn landed(out: &Run, layer: usize, position: usize, injected: &[f32]) -> bool {
    let fired = Firing {
        layer,
        site: SublayerSite::Ffn,
        position,
        kind: InterventionKind::Replace,
    };
    out.firings == [fired]
        && out.carriers.get(&(layer, position)).is_some_and(|carrier| {
            carrier.len() == injected.len()
                && carrier
                    .iter()
                    .zip(injected)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
        })
}

/// A donor's carrier may be placed in a target only at equal coordinates:
/// equal prompt length, hence equal absolute positions, and the prefix
/// generated at those positions in both unmodified runs.
fn compatible(
    prefix: &[u32],
    target: &Region,
    target_run: &Run,
    donor: &Region,
    donor_run: &Run,
) -> Result<()> {
    if target.code == donor.code {
        return Err(format!("{} is its own donor", target.code).into());
    }
    if target.tokens.len() != donor.tokens.len() {
        return Err(format!(
            "{} and {} differ in prompt length",
            target.code, donor.code
        )
        .into());
    }
    for (region, out) in [(target, target_run), (donor, donor_run)] {
        if !out.continuation.starts_with(prefix) {
            return Err(format!("{} does not continue with the prefix", region.code).into());
        }
    }
    Ok(())
}

fn carrier_hashes(protocol: &Protocol, n: usize, out: &Run) -> Result<Value> {
    let mut map = Map::new();
    for &layer in &protocol.layers {
        for (name, _) in SITES {
            let carrier = out
                .carriers
                .get(&(layer, position(name, n)?))
                .ok_or("carrier absent")?;
            map.insert(format!("{layer}|{name}"), json!(vector_sha256(carrier)));
        }
    }
    Ok(Value::Object(map))
}

fn natural_json(protocol: &Protocol, region: &Region, out: &Run) -> Result<Value> {
    Ok(json!({
        "code": region.code,
        "continuation": out.continuation,
        "logit_sha256": out.logit_hashes,
        "carrier_sha256": carrier_hashes(protocol, region.tokens.len(), out)?,
    }))
}

fn open_lines(path: &Path) -> Result<BufWriter<File>> {
    Ok(BufWriter::new(
        File::options().write(true).create_new(true).open(path)?,
    ))
}

fn partial(lines: &Path) -> PathBuf {
    let mut name = lines.as_os_str().to_owned();
    name.push(".partial");
    name.into()
}

/// Rename the row lines into place, then write the manifest last and
/// atomically: its presence, with status `complete`, is the only state that
/// admits the output as evidence.
fn complete(output: &Path, mut manifest: Value, lines: &[PathBuf]) -> Result<()> {
    let mut hashes = Map::new();
    for path in lines {
        std::fs::rename(partial(path), path)?;
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or("line file name")?;
        hashes.insert(name.to_string(), json!(file_sha(path)?));
    }
    manifest["status"] = json!("complete");
    manifest["lines_sha256"] = Value::Object(hashes);
    let pending = output.join("manifest.json.partial");
    std::fs::write(&pending, serde_json::to_vec_pretty(&manifest)?)?;
    std::fs::rename(pending, output.join("manifest.json"))?;
    Ok(())
}

/// Every region's unmodified run, written as it is made.
fn natural_runs(
    protocol: &Protocol,
    out: &mut BufWriter<File>,
    plan: &ComponentOpPlan,
    ops: &PreparedOperands,
    backend: &ProductionBackend,
) -> Result<Vec<Run>> {
    let mut runs = Vec::with_capacity(protocol.regions.len());
    for (index, region) in protocol.regions.iter().enumerate() {
        let made = natural(protocol, region, plan, ops, backend)?;
        writeln!(out, "{}", natural_json(protocol, region, &made)?)?;
        eprintln!("natural {}/{}", index + 1, protocol.regions.len());
        runs.push(made);
    }
    out.flush()?;
    Ok(runs)
}

/// The bound baseline must be exactly what this executable reproduces, for
/// every region the protocol names.
fn check_baseline(path: &Path, protocol: &Protocol, runs: &[Run]) -> Result<()> {
    let mut bound = BTreeMap::new();
    for line in std::fs::read_to_string(path)?.lines() {
        let record: Value = serde_json::from_str(line)?;
        bound.insert(text(&record["code"], "baseline code")?, record);
    }
    for (region, made) in protocol.regions.iter().zip(runs) {
        let record = bound
            .get(&region.code)
            .ok_or_else(|| format!("{} is not in the bound baseline", region.code))?;
        if *record != natural_json(protocol, region, made)? {
            return Err(format!(
                "unmodified run departs from the bound baseline: {}",
                region.code
            )
            .into());
        }
    }
    Ok(())
}

/// Identity for one region at every address: its own carrier, replaced where
/// it was captured, must be the unmodified run bit for bit.
fn identities(
    protocol: &Protocol,
    region: &Region,
    own: &Run,
    plan: &ComponentOpPlan,
    ops: &PreparedOperands,
    backend: &ProductionBackend,
) -> Result<usize> {
    let n = region.tokens.len();
    let mut made = 0;
    for &layer in &protocol.layers {
        for (name, _) in SITES {
            let at = position(name, n)?;
            let carrier = &own.carriers[&(layer, at)];
            let interventions = replace(layer, at, carrier, &region.code)?;
            let identity = run(
                protocol,
                &region.tokens,
                protocol.continuation,
                points(protocol, n),
                &interventions,
                plan,
                ops,
                backend,
            )?;
            if !landed(&identity, layer, at, carrier)
                || identity.continuation != own.continuation
                || identity.logit_hashes != own.logit_hashes
            {
                return Err(format!(
                    "identity replay failed: {} layer {layer} at {name}",
                    region.code
                )
                .into());
            }
            made += 1;
        }
    }
    Ok(made)
}

/// The tokens forced in a transfer arm's two readouts: the target's own path
/// up to the answer position, and the start of its free continuation.
fn forced_tokens(
    prefix_len: usize,
    region: &Region,
    own: &Run,
    k: usize,
    site: &str,
) -> Result<(Vec<u32>, Vec<u32>)> {
    // c[0..=1+k]: the prefix and the k path tokens; the next token is the country.
    let path = own
        .continuation
        .get(..prefix_len + k)
        .ok_or("the baseline continuation is shorter than the path")?;
    let mut to_answer = region.tokens.clone();
    to_answer.extend_from_slice(path);
    let mut free = region.tokens.clone();
    if site == "in" {
        free.extend_from_slice(&own.continuation[..prefix_len]);
    }
    Ok((to_answer, free))
}

#[allow(clippy::too_many_arguments)]
fn transplant(
    protocol: &Protocol,
    baseline: &Path,
    output: &Path,
    manifest: Value,
    plan: &ComponentOpPlan,
    ops: &PreparedOperands,
    backend: &ProductionBackend,
    selected: &SelectedOutputHead,
) -> Result<()> {
    let natural_lines = output.join("natural.jsonl");
    let outcome_lines = output.join("outcomes.jsonl");
    let mut out = open_lines(&partial(&natural_lines))?;
    let runs = natural_runs(protocol, &mut out, plan, ops, backend)?;
    drop(out);
    check_baseline(baseline, protocol, &runs)?;
    let index: BTreeMap<&str, usize> = protocol
        .regions
        .iter()
        .enumerate()
        .map(|(i, region)| (region.code.as_str(), i))
        .collect();
    let find = |code: &str| -> Result<usize> {
        index
            .get(code)
            .copied()
            .ok_or_else(|| format!("{code} is not among the executed regions").into())
    };

    // Coordinates for every transplant, and identity for every target, before
    // any transfer arm executes. A failure here stops the run with no
    // transfer outcome computed.
    for (i, target) in protocol.targets.iter().enumerate() {
        let a = find(&target.code)?;
        for donor in [&target.b, &target.c] {
            let d = find(donor)?;
            compatible(
                &protocol.prefix,
                &protocol.regions[a],
                &runs[a],
                &protocol.regions[d],
                &runs[d],
            )?;
        }
        identities(protocol, &protocol.regions[a], &runs[a], plan, ops, backend)?;
        eprintln!("identity {}/{}", i + 1, protocol.targets.len());
    }

    let mut out = open_lines(&partial(&outcome_lines))?;
    for (i, target) in protocol.targets.iter().enumerate() {
        let a = find(&target.code)?;
        let (region, own) = (&protocol.regions[a], &runs[a]);
        let n = region.tokens.len();
        let mut layers = Map::new();
        for &layer in &protocol.layers {
            let mut arms = Map::new();
            for (arm, site, role) in TRANSFER {
                let donor_code = if role == "b" { &target.b } else { &target.c };
                let d = find(donor_code)?;
                let at = position(site, n)?;
                let vector = &runs[d].carriers[&(layer, at)];
                let interventions = replace(layer, at, vector, donor_code)?;
                let (to_answer, free) =
                    forced_tokens(protocol.prefix.len(), region, own, target.k, site)?;
                let greedy = if site == "in" {
                    protocol.free_after_prefix
                } else {
                    protocol.continuation
                };
                // Two separate full runs from the first token, each with a
                // fresh cache and its own landing check.
                let forced = run(
                    protocol,
                    &to_answer,
                    1,
                    points(protocol, n),
                    &interventions,
                    plan,
                    ops,
                    backend,
                )?;
                let freed = run(
                    protocol,
                    &free,
                    greedy,
                    points(protocol, n),
                    &interventions,
                    plan,
                    ops,
                    backend,
                )?;
                if !landed(&forced, layer, at, vector) || !landed(&freed, layer, at, vector) {
                    return Err(format!(
                        "arm {arm} did not land once: {} layer {layer}",
                        target.code
                    )
                    .into());
                }
                arms.insert(
                    arm.to_string(),
                    json!({
                        "donor": donor_code,
                        "donor_carrier_sha256": vector_sha256(vector),
                        "donor_readout": ops.readout_carrier_selected(backend, vector, selected)?,
                        "forced_tokens": to_answer.len() - n,
                        "next": forced.continuation[0],
                        "next_logit_sha256": forced.logit_hashes[0],
                        "candidate_logits": forced.first_logits,
                        "free": freed.continuation,
                        "free_logit_sha256": freed.logit_hashes,
                    }),
                );
            }
            layers.insert(layer.to_string(), Value::Object(arms));
        }
        let record = json!({"code": target.code, "k": target.k, "identities": protocol.layers.len() * SITES.len(), "layers": layers});
        writeln!(out, "{record}")?;
        eprintln!("transplant {}/{}", i + 1, protocol.targets.len());
    }
    out.flush()?;
    drop(out);
    complete(output, manifest, &[natural_lines, outcome_lines])
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let stage = args.first().map(String::as_str).unwrap_or("");
    if !matches!(stage, "baseline" | "qualify" | "transplant") || args.len() != 3 {
        return Err("Usage: gwbreadcrumb1 baseline|qualify|transplant PROTOCOL OUTPUT".into());
    }
    let protocol_path = Path::new(&args[1]);
    let value: Value = serde_json::from_slice(&std::fs::read(protocol_path)?)?;
    let protocol = parse_protocol(&value)?;
    let executable = file_sha(&std::env::current_exe()?)?;

    // The lock: donor carriers are placed only under a protocol sealed to
    // this binary. The other stages refuse a protocol that names targets.
    let sealed = value["status"] == "sealed";
    match stage {
        "transplant" if !(sealed && value["executable_sha256"] == executable.as_str()) => {
            return Err("transplant requires a protocol sealed to this executable".into());
        }
        "baseline" if value["status"] != "stage_b" || !protocol.targets.is_empty() => {
            return Err("the baseline runs on a stage-B protocol with no targets".into());
        }
        "qualify" if value["status"] != "qualification" || !protocol.targets.is_empty() => {
            return Err("qualification runs on a qualification protocol with no targets".into());
        }
        _ => {}
    }
    let container = Path::new(value["container"].as_str().ok_or("container absent")?);
    if sealed {
        let identity = value["container_identity"]
            .as_object()
            .ok_or("container identity absent")?;
        if identity.is_empty() {
            return Err("container identity is empty".into());
        }
        for (name, bound) in identity {
            if bound != file_sha(&container.join(name))?.as_str() {
                return Err(format!("container changed since the seal: {name}").into());
            }
        }
        let document = Path::new(
            value["document"]["path"]
                .as_str()
                .ok_or("document path absent")?,
        );
        if value["document"]["sha256"] != file_sha(document)?.as_str() {
            return Err("protocol document changed since the seal".into());
        }
    }

    let inspection = inspect_container(container, true)?;
    let outcome = plan_component_ops(&inspection, container, "target")?;
    if !inspection.is_coherent() || !outcome.closed() {
        return Err("incoherent model".into());
    }
    let plan = outcome.plan.ok_or("plan absent")?;
    let plan_sha = sha(&serde_json::to_vec(&plan)?);
    if sealed && value["plan_sha256"] != plan_sha.as_str() {
        return Err("plan changed since the seal".into());
    }
    let store = OperandStore::open(container, &inspection)?;
    let backend = ProductionBackend::new();
    let ops = PreparedOperands::load(&plan, &store, &backend, ExecutionSlice::Full)?;
    if plan.layers.len() != LAYERS || ops.hidden() != HIDDEN {
        return Err("model geometry changed".into());
    }
    let selected = ops.select_output_head(&protocol.candidates)?;

    let output = Path::new(&args[2]);
    std::fs::create_dir(output)?;
    let manifest = json!({
        "schema": MANIFEST_SCHEMA,
        "stage": stage,
        "protocol_sha256": file_sha(protocol_path)?,
        "executable_sha256": executable,
        "plan_sha256": plan_sha,
        "regions": protocol.regions.len(),
        "targets": protocol.targets.len(),
        "layers": protocol.layers,
    });
    if stage == "transplant" {
        let baseline = Path::new(
            value["baseline"]["path"]
                .as_str()
                .ok_or("baseline path absent")?,
        );
        if value["baseline"]["sha256"] != file_sha(baseline)?.as_str() {
            return Err("bound baseline changed".into());
        }
        return transplant(
            &protocol, baseline, output, manifest, &plan, &ops, &backend, &selected,
        );
    }
    let lines = output.join("natural.jsonl");
    let mut out = open_lines(&partial(&lines))?;
    let runs = natural_runs(&protocol, &mut out, &plan, &ops, &backend)?;
    drop(out);
    let mut manifest = manifest;
    if stage == "qualify" {
        let mut made = 0;
        for (i, (region, own)) in protocol.regions.iter().zip(&runs).enumerate() {
            made += identities(&protocol, region, own, &plan, &ops, &backend)?;
            eprintln!("identity {}/{}", i + 1, protocol.regions.len());
        }
        manifest["identities"] = json!(made);
    }
    complete(output, manifest, &[lines])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn protocol_json() -> Value {
        json!({
            "schema": SCHEMA,
            "status": "sealed",
            "address": {"site": "ffn", "layers": [26, 23, 20]},
            "prefix_token_ids": [50, 51],
            "continuation_tokens": 14,
            "free_tokens_after_prefix": 12,
            "candidate_token_ids": [5, 9],
            "regions": [{"code": "a", "token_ids": [2, 7, 9]},
                        {"code": "b", "token_ids": [2, 8, 9]},
                        {"code": "c", "token_ids": [2, 6, 9]}],
            "targets": [{"code": "a", "b": "b", "c": "c", "k": 2}],
        })
    }

    fn made(continuation: Vec<u32>, carriers: Vec<(Point, Vec<f32>)>, firings: Vec<Firing>) -> Run {
        Run {
            continuation,
            logit_hashes: Vec::new(),
            first_logits: Vec::new(),
            carriers: carriers.into_iter().collect(),
            firings,
        }
    }

    fn region(code: &str, tokens: &[u32]) -> Region {
        Region {
            code: code.to_string(),
            tokens: tokens.to_vec(),
        }
    }

    #[test]
    fn argmax_takes_the_lowest_index_on_a_tie_and_refuses_non_finite() {
        assert_eq!(argmax(&[0.0, 3.0, 3.0, -1.0]).unwrap(), 1);
        assert!(argmax(&[0.0, f32::NAN]).is_err());
        assert!(argmax(&[]).is_err());
    }

    #[test]
    fn logit_hashes_distinguish_bit_patterns_not_values() {
        assert_ne!(logits_sha(&[0.0]), logits_sha(&[-0.0]));
        assert_eq!(logits_sha(&[1.5, 2.5]), logits_sha(&[1.5, 2.5]));
    }

    #[test]
    fn a_protocol_parses_and_its_refusals_name_the_field() {
        let protocol = parse_protocol(&protocol_json()).unwrap();
        assert_eq!(protocol.layers, vec![26, 23, 20]);
        assert_eq!(protocol.prefix, vec![50, 51]);
        assert_eq!((protocol.continuation, protocol.free_after_prefix), (14, 12));
        assert_eq!(protocol.targets[0].k, 2);
        assert_eq!(protocol.regions[1].tokens, vec![2, 8, 9]);

        let mut wrong_site = protocol_json();
        wrong_site["address"]["site"] = json!("attention");
        assert!(parse_protocol(&wrong_site).is_err());
        let mut deep = protocol_json();
        deep["address"]["layers"] = json!([34]);
        assert!(parse_protocol(&deep).is_err());
        let mut long_prefix = protocol_json();
        long_prefix["prefix_token_ids"] = json!([50, 51, 52]);
        assert!(parse_protocol(&long_prefix).is_err());
        // The immediate-token exclusion: the country straight after " in".
        let mut immediate = protocol_json();
        immediate["targets"][0]["k"] = json!(0);
        assert!(parse_protocol(&immediate).is_err());
        let mut no_donor = protocol_json();
        no_donor["targets"][0] = json!({"code": "a", "b": "b", "k": 2});
        assert!(parse_protocol(&no_donor).is_err());
    }

    #[test]
    fn the_two_sites_are_the_last_prompt_token_and_two_positions_on() {
        let protocol = parse_protocol(&protocol_json()).unwrap();
        assert_eq!(position("is", 7).unwrap(), 6);
        assert_eq!(position("in", 7).unwrap(), 8);
        assert!(position("located", 7).is_err());
        assert_eq!(
            points(&protocol, 7),
            vec![(26, 6), (26, 8), (23, 6), (23, 8), (20, 6), (20, 8)]
        );
    }

    #[test]
    fn the_tap_keeps_ffn_writes_at_wanted_points_and_flags_ambiguity() {
        let after = [1.0_f32];
        let record = |layer, site, position, layer_scale| CarrierWriteRecord {
            layer,
            site,
            position,
            delta: &after,
            after: &after,
            layer_scale,
        };
        let mut tap = Tap {
            wanted: vec![(26, 6), (23, 8)],
            got: BTreeMap::new(),
            error: false,
        };
        tap.carrier_write(record(26, SublayerSite::Attention, 6, None));
        tap.carrier_write(record(26, SublayerSite::Ffn, 5, None));
        tap.carrier_write(record(25, SublayerSite::Ffn, 6, None));
        assert!(tap.got.is_empty() && !tap.error);
        tap.carrier_write(record(26, SublayerSite::Ffn, 6, None));
        tap.carrier_write(record(23, SublayerSite::Ffn, 8, None));
        assert_eq!(tap.got.len(), 2);
        assert!(!tap.error);
        // A second write at one address, or a scaled layer, is not a carrier.
        tap.carrier_write(record(26, SublayerSite::Ffn, 6, None));
        assert!(tap.error);
        let mut scaled = Tap {
            wanted: vec![(26, 6)],
            got: BTreeMap::new(),
            error: false,
        };
        scaled.carrier_write(record(26, SublayerSite::Ffn, 6, Some(2.0)));
        assert!(scaled.error);
    }

    #[test]
    fn an_arm_lands_only_with_its_one_firing_and_the_injected_bits_at_the_address() {
        let fired = Firing {
            layer: 26,
            site: SublayerSite::Ffn,
            position: 8,
            kind: InterventionKind::Replace,
        };
        let injected = [1.0_f32, 0.0];
        let at = |carrier: Vec<f32>, firings| made(vec![], vec![((26, 8), carrier)], firings);
        assert!(landed(&at(injected.to_vec(), vec![fired]), 26, 8, &injected));
        // Fired, but the carrier is not the injected vector.
        assert!(!landed(&at(vec![1.0, -0.0], vec![fired]), 26, 8, &injected));
        // The right vector with no firing, or two.
        assert!(!landed(&at(injected.to_vec(), vec![]), 26, 8, &injected));
        assert!(!landed(&at(injected.to_vec(), vec![fired, fired]), 26, 8, &injected));
        // A firing at another layer, position, site or of another kind.
        for other in [
            Firing { layer: 23, ..fired },
            Firing { position: 6, ..fired },
            Firing { site: SublayerSite::Attention, ..fired },
            Firing { kind: InterventionKind::Zero, ..fired },
        ] {
            assert!(!landed(&at(injected.to_vec(), vec![other]), 26, 8, &injected));
        }
        // The right firing, but the carrier was captured somewhere else.
        let elsewhere = made(vec![], vec![((26, 6), injected.to_vec())], vec![fired]);
        assert!(!landed(&elsewhere, 26, 8, &injected));
    }

    #[test]
    fn a_donor_is_placed_only_at_equal_coordinates() {
        let prefix = [50, 51];
        let with = |continuation: &[u32]| made(continuation.to_vec(), vec![], vec![]);
        let a = region("a", &[2, 7, 9]);
        let b = region("b", &[2, 8, 9]);
        assert!(compatible(&prefix, &a, &with(&[50, 51, 3]), &b, &with(&[50, 51, 4])).is_ok());
        // A longer prompt puts " in" at another absolute position.
        let long = region("l", &[2, 8, 8, 9]);
        assert!(compatible(&prefix, &a, &with(&[50, 51]), &long, &with(&[50, 51])).is_err());
        // Either run without the prefix.
        assert!(compatible(&prefix, &a, &with(&[50, 51]), &b, &with(&[50, 52])).is_err());
        assert!(compatible(&prefix, &a, &with(&[49, 51]), &b, &with(&[50, 51])).is_err());
        // A region is never its own donor.
        assert!(compatible(&prefix, &a, &with(&[50, 51]), &a, &with(&[50, 51])).is_err());
    }

    #[test]
    fn forced_tokens_stop_at_the_answer_position_and_free_runs_start_per_site() {
        let a = region("a", &[2, 7, 9]);
        // Baseline: prefix, two path tokens, then the country (77).
        let own = made(vec![50, 51, 60, 61, 77, 5], vec![], vec![]);
        let (to_answer, free) = forced_tokens(2, &a, &own, 2, "in").unwrap();
        assert_eq!(to_answer, vec![2, 7, 9, 50, 51, 60, 61]);
        assert_eq!(free, vec![2, 7, 9, 50, 51]);
        // At the last prompt token the free run starts from the prompt alone;
        // the forced run still carries the prefix and the path.
        let (to_answer, free) = forced_tokens(2, &a, &own, 2, "is").unwrap();
        assert_eq!(to_answer, vec![2, 7, 9, 50, 51, 60, 61]);
        assert_eq!(free, vec![2, 7, 9]);
        // The answer position is never the replaced position: k >= 1 leaves a token between.
        assert!(to_answer.len() - 1 > position("in", a.tokens.len()).unwrap());
        assert!(forced_tokens(2, &a, &own, 9, "in").is_err());
    }
}
