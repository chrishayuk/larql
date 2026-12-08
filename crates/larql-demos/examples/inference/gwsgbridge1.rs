//! GW-SG-BRIDGE-1 runner: the natural-only census and the sealed carrier-transfer replay.
//!
//! `census` executes only unmodified prompts and is admitted on a draft
//! protocol. `replay` arms interventions and refuses unless the protocol is
//! sealed to this executable. See `docs/gw-sg-bridge-1b.md`. Paths in a protocol
//! are relative to the repository root, where the runner is started.
use std::collections::BTreeMap;
use std::error::Error;
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::Path;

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
    observe::AttentionHeadRecord,
    operands::OperandStore,
    prepared::{ExecutionSlice, PreparedOperands, SelectedOutputHead},
    production::ProductionBackend,
};
use larql_vindex::format::vindex3::opplan::{plan_component_ops, ComponentOpPlan};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

const SCHEMA: &str = "larql.gwsgbridge1.protocol.v1";
const HIDDEN: usize = 2560;
const LAYERS: usize = 34;
/// Arms that replace the carrier with another run's, in execution order.
const DONOR_ARMS: [&str; 3] = ["R", "E", "X"];

/// The protocol fields the runner executes from.
struct Protocol {
    patch_layer: usize,
    read_layer: usize,
    read_head: usize,
    continuation: usize,
    permutation: Vec<usize>,
    candidates: Vec<u32>,
    rows: Vec<Row>,
}

struct Row {
    edge_id: String,
    tokens: Vec<u32>,
    donors: BTreeMap<String, String>,
}

/// What one execution of one prompt under one arm produced.
struct ArmRun {
    continuation: Vec<u32>,
    /// One hash per emitted token: the full logits that chose it.
    logit_hashes: Vec<String>,
    /// The logits that chose the first token, at the candidate tokens.
    first_logits: Vec<f32>,
    /// The carrier leaving the patch address at the final prompt position.
    carrier: Vec<f32>,
    /// The carrier after the read layer's attention write, same position.
    after_read: Vec<f32>,
    /// The read head's attention distribution at that position.
    read_weights: Vec<f32>,
    read_source_start: usize,
    firings: Vec<Firing>,
}

/// Captures the patch-address carrier, the read layer's attention write and
/// the read head's distribution at one position. Every arm, the natural one
/// included, runs under this same observer.
struct Tap {
    target: usize,
    patch_layer: usize,
    read_layer: usize,
    read_head: usize,
    carrier: Vec<f32>,
    after_read: Vec<f32>,
    read_weights: Vec<f32>,
    read_source_start: usize,
    error: bool,
}

impl StepObserver for Tap {
    fn event(&mut self, _: StepEvent) {}
    fn wants_attention_heads(&self) -> bool {
        true
    }
    fn wants_attention_heads_at(&self, layer: usize, position: usize) -> bool {
        layer == self.read_layer && position == self.target
    }
    fn attention_head(&mut self, layer: usize, record: AttentionHeadRecord<'_>) {
        if layer == self.read_layer
            && record.position == self.target
            && record.head == self.read_head
        {
            self.error |= !self.read_weights.is_empty();
            self.read_weights = record.weights.to_vec();
            self.read_source_start = record.source_start;
        }
    }
    fn carrier_write(&mut self, record: CarrierWriteRecord<'_>) {
        if record.position != self.target {
            return;
        }
        if record.layer == self.patch_layer && record.site == SublayerSite::Ffn {
            // The address is the carrier before any layer scale; a scaled
            // layer would make "leaving L23" and "entering L24" differ.
            self.error |= !self.carrier.is_empty() || record.layer_scale.is_some();
            self.carrier = record.after.to_vec();
        }
        if record.layer == self.read_layer && record.site == SublayerSite::Attention {
            self.error |= !self.after_read.is_empty();
            self.after_read = record.after.to_vec();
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
    let mut best = 0;
    for (index, value) in logits.iter().enumerate() {
        if !value.is_finite() {
            return Err("non-finite logit".into());
        }
        if *value > logits[best] {
            best = index;
        }
    }
    if logits.is_empty() {
        return Err("empty logits".into());
    }
    Ok(best as u32)
}

/// `out[i] = vector[order[i]]`.
fn permute(vector: &[f32], order: &[usize]) -> Result<Vec<f32>> {
    if order.len() != vector.len() {
        return Err("permutation and vector widths differ".into());
    }
    Ok(order.iter().map(|&from| vector[from]).collect())
}

fn unsigned(value: &Value, what: &str) -> Result<usize> {
    Ok(value.as_u64().ok_or_else(|| format!("{what} absent"))? as usize)
}

fn unsigned_list(value: &Value, what: &str) -> Result<Vec<usize>> {
    value
        .as_array()
        .ok_or_else(|| format!("{what} absent"))?
        .iter()
        .map(|v| unsigned(v, what))
        .collect()
}

fn parse_protocol(value: &Value) -> Result<Protocol> {
    if value["schema"] != SCHEMA {
        return Err("unknown protocol schema".into());
    }
    if value["address"]["site"] != "ffn" {
        return Err("the patch address must be an FFN site".into());
    }
    let permutation = unsigned_list(&value["permutation"], "permutation")?;
    let mut sorted = permutation.clone();
    sorted.sort_unstable();
    if sorted != (0..HIDDEN).collect::<Vec<_>>() {
        return Err("permutation is not a permutation of the hidden width".into());
    }
    let mut rows = Vec::new();
    for row in value["rows"].as_array().ok_or("rows absent")? {
        let mut donors = BTreeMap::new();
        for arm in DONOR_ARMS {
            let donor = row["donors"][arm].as_str().ok_or("donor absent")?;
            donors.insert(arm.to_string(), donor.to_string());
        }
        rows.push(Row {
            edge_id: row["edge_id"].as_str().ok_or("edge id absent")?.to_string(),
            tokens: unsigned_list(&row["token_ids"], "token ids")?
                .into_iter()
                .map(|t| t as u32)
                .collect(),
            donors,
        });
    }
    Ok(Protocol {
        patch_layer: unsigned(&value["address"]["layer"], "patch layer")?,
        read_layer: unsigned(&value["read"]["layer"], "read layer")?,
        read_head: unsigned(&value["read"]["head"], "read head")?,
        continuation: unsigned(&value["continuation_tokens"], "continuation length")?,
        permutation,
        candidates: unsigned_list(&value["candidate_token_ids"], "candidate tokens")?
            .into_iter()
            .map(|t| t as u32)
            .collect(),
        rows,
    })
}

/// Execute one prompt and its greedy continuation under `interventions`.
fn run_arm(
    protocol: &Protocol,
    row: &Row,
    interventions: &InterventionPlan,
    plan: &ComponentOpPlan,
    ops: &PreparedOperands,
    backend: &ProductionBackend,
) -> Result<ArmRun> {
    let target = row.tokens.len().checked_sub(1).ok_or("empty prompt")?;
    let mut tap = Tap {
        target,
        patch_layer: protocol.patch_layer,
        read_layer: protocol.read_layer,
        read_head: protocol.read_head,
        carrier: Vec::new(),
        after_read: Vec::new(),
        read_weights: Vec::new(),
        read_source_start: 0,
        error: false,
    };
    let mut kv = RowKvState::default();
    let mut session = DecodeSession::over_prepared(plan, ops, backend, &mut kv)?;
    let none = HeadInterventionPlan::none();
    let mut firings = Vec::new();
    let mut logits = None;
    for &token in &row.tokens {
        let out = session.step_intervened(token, &mut tap, interventions, &none)?;
        firings.extend(out.firings);
        logits = out.logits;
    }
    let mut continuation = Vec::with_capacity(protocol.continuation);
    let mut logit_hashes = Vec::with_capacity(protocol.continuation);
    let mut first_logits = Vec::new();
    for step in 0..protocol.continuation {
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
        if step + 1 < protocol.continuation {
            let out = session.step_intervened(token, &mut tap, interventions, &none)?;
            firings.extend(out.firings);
            logits = out.logits;
        }
    }
    if tap.error
        || tap.carrier.len() != HIDDEN
        || tap.after_read.len() != HIDDEN
        || tap.read_weights.is_empty()
    {
        return Err(format!("capture failed: {}", row.edge_id).into());
    }
    Ok(ArmRun {
        continuation,
        logit_hashes,
        first_logits,
        carrier: tap.carrier,
        after_read: tap.after_read,
        read_weights: tap.read_weights,
        read_source_start: tap.read_source_start,
        firings,
    })
}

fn replace(
    protocol: &Protocol,
    position: usize,
    vector: Vec<f32>,
    provenance: VectorProvenance,
) -> Result<InterventionPlan> {
    let address = Address::new(protocol.patch_layer, SublayerSite::Ffn, [position])?;
    Ok(InterventionPlan::none().with(Intervention::replace(address, vector, provenance)?)?)
}

fn captured(
    protocol: &Protocol,
    run_id: &str,
    position: usize,
    vector: &[f32],
) -> VectorProvenance {
    VectorProvenance::Captured {
        run_id: run_id.to_string(),
        layer: protocol.patch_layer,
        site: SublayerSite::Ffn,
        position,
        sha256: vector_sha256(vector),
    }
}

fn arm_json(
    run: &ArmRun,
    ops: &PreparedOperands,
    backend: &ProductionBackend,
    selected: &SelectedOutputHead,
) -> Result<Value> {
    Ok(json!({
        "continuation": run.continuation,
        "logit_sha256": run.logit_hashes,
        "first_logits": run.first_logits,
        "proximal": ops.readout_carrier_selected(backend, &run.after_read, selected)?,
        "read_weights": run.read_weights,
        "read_source_start": run.read_source_start,
        "carrier_sha256": vector_sha256(&run.carrier),
        "firings": run.firings.len(),
    }))
}

fn open_lines(path: &Path) -> Result<BufWriter<File>> {
    Ok(BufWriter::new(
        File::options().write(true).create_new(true).open(path)?,
    ))
}

/// The name the row lines carry until the run completes.
fn partial(lines: &Path) -> std::path::PathBuf {
    let mut name = lines.as_os_str().to_owned();
    name.push(".partial");
    name.into()
}

/// Rename the row lines into place, then write the manifest last and
/// atomically: its presence, with status `complete`, is the only state that
/// admits the output as evidence. A run that stops early leaves only a
/// `.partial` file and no manifest.
fn complete(output: &Path, mut manifest: Value, lines: &Path) -> Result<()> {
    std::fs::rename(partial(lines), lines)?;
    manifest["status"] = json!("complete");
    manifest["lines_sha256"] = json!(file_sha(lines)?);
    let pending = output.join("manifest.json.partial");
    std::fs::write(&pending, serde_json::to_vec_pretty(&manifest)?)?;
    std::fs::rename(pending, output.join("manifest.json"))?;
    Ok(())
}

fn natural_runs(
    protocol: &Protocol,
    plan: &ComponentOpPlan,
    ops: &PreparedOperands,
    backend: &ProductionBackend,
) -> Result<Vec<ArmRun>> {
    let mut runs = Vec::with_capacity(protocol.rows.len());
    for (index, row) in protocol.rows.iter().enumerate() {
        let run = run_arm(protocol, row, &InterventionPlan::none(), plan, ops, backend)?;
        if !run.firings.is_empty() {
            return Err("a natural run fired an intervention".into());
        }
        eprintln!("natural {}/{}", index + 1, protocol.rows.len());
        runs.push(run);
    }
    Ok(runs)
}

fn census(
    protocol: &Protocol,
    output: &Path,
    manifest: Value,
    plan: &ComponentOpPlan,
    ops: &PreparedOperands,
    backend: &ProductionBackend,
    selected: &SelectedOutputHead,
) -> Result<()> {
    let lines = output.join("natural.jsonl");
    let mut out = open_lines(&partial(&lines))?;
    for (row, run) in protocol
        .rows
        .iter()
        .zip(natural_runs(protocol, plan, ops, backend)?)
    {
        let record = json!({"edge_id": row.edge_id, "N": arm_json(&run, ops, backend, selected)?});
        writeln!(out, "{record}")?;
    }
    out.flush()?;
    drop(out);
    complete(output, manifest, &lines)
}

/// The bound census must be exactly what this executable reproduces.
fn check_census(path: &Path, protocol: &Protocol, natural: &[ArmRun]) -> Result<()> {
    let text = std::fs::read_to_string(path)?;
    let lines: Vec<&str> = text.lines().collect();
    if lines.len() != protocol.rows.len() {
        return Err("census row count differs from the protocol".into());
    }
    for ((line, row), run) in lines.iter().zip(&protocol.rows).zip(natural) {
        let record: Value = serde_json::from_str(line)?;
        let same = record["edge_id"] == row.edge_id.as_str()
            && record["N"]["continuation"] == json!(run.continuation)
            && record["N"]["logit_sha256"] == json!(run.logit_hashes)
            && record["N"]["carrier_sha256"] == vector_sha256(&run.carrier).as_str();
        if !same {
            return Err(
                format!("natural run departs from the bound census: {}", row.edge_id).into(),
            );
        }
    }
    Ok(())
}

/// The one firing an intervened arm must report, and the vector that must
/// then be on the carrier: a seam that fired without writing would pass a
/// count alone.
fn landed(
    protocol: &Protocol,
    run: &ArmRun,
    position: usize,
    kind: InterventionKind,
    injected: &[f32],
) -> bool {
    let fired = Firing {
        layer: protocol.patch_layer,
        site: SublayerSite::Ffn,
        position,
        kind,
    };
    run.firings == [fired]
        && run.carrier.len() == injected.len()
        && run
            .carrier
            .iter()
            .zip(injected)
            .all(|(a, b)| a.to_bits() == b.to_bits())
}

#[allow(clippy::too_many_arguments)]
fn replay(
    protocol: &Protocol,
    census_path: &Path,
    output: &Path,
    manifest: Value,
    plan: &ComponentOpPlan,
    ops: &PreparedOperands,
    backend: &ProductionBackend,
    selected: &SelectedOutputHead,
) -> Result<()> {
    let natural = natural_runs(protocol, plan, ops, backend)?;
    check_census(census_path, protocol, &natural)?;
    let index: BTreeMap<&str, usize> = protocol
        .rows
        .iter()
        .enumerate()
        .map(|(i, row)| (row.edge_id.as_str(), i))
        .collect();

    // G0 for every row before any transfer arm executes: the row's own
    // carrier, replaced at its own address, is the natural run. A failure
    // here stops the run with no transfer outcome computed.
    let mut identities = Vec::with_capacity(protocol.rows.len());
    for (i, row) in protocol.rows.iter().enumerate() {
        let position = row.tokens.len() - 1;
        let own = &natural[i];
        let provenance = captured(protocol, &row.edge_id, position, &own.carrier);
        let interventions = replace(protocol, position, own.carrier.clone(), provenance)?;
        let identity = run_arm(protocol, row, &interventions, plan, ops, backend)?;
        if !landed(
            protocol,
            &identity,
            position,
            InterventionKind::Replace,
            &own.carrier,
        ) || identity.continuation != own.continuation
            || identity.logit_hashes != own.logit_hashes
        {
            return Err(format!("G0 identity replay failed: {}", row.edge_id).into());
        }
        eprintln!("identity {}/{}", i + 1, protocol.rows.len());
        identities.push(identity);
    }

    let lines = output.join("outcomes.jsonl");
    let mut out = open_lines(&partial(&lines))?;
    for (i, row) in protocol.rows.iter().enumerate() {
        let position = row.tokens.len() - 1;
        let mut record = json!({
            "edge_id": row.edge_id,
            "N": arm_json(&natural[i], ops, backend, selected)?,
            "I": arm_json(&identities[i], ops, backend, selected)?,
        });

        let mut arms: Vec<(&str, InterventionKind, Vec<f32>, InterventionPlan)> = Vec::new();
        for arm in DONOR_ARMS {
            let donor_index = *index
                .get(row.donors[arm].as_str())
                .ok_or("donor outside the executed rows")?;
            let donor = &protocol.rows[donor_index];
            let vector = natural[donor_index].carrier.clone();
            let provenance = captured(protocol, &donor.edge_id, donor.tokens.len() - 1, &vector);
            let interventions = replace(protocol, position, vector.clone(), provenance)?;
            arms.push((arm, InterventionKind::Replace, vector, interventions));
        }
        let relation_donor = &natural[index[row.donors["R"].as_str()]].carrier;
        let scrambled = permute(relation_donor, &protocol.permutation)?;
        let literal = VectorProvenance::Literal {
            sha256: vector_sha256(&scrambled),
        };
        let interventions = replace(protocol, position, scrambled.clone(), literal)?;
        arms.push(("P", InterventionKind::Replace, scrambled, interventions));
        let address = Address::new(protocol.patch_layer, SublayerSite::Ffn, [position])?;
        let zeroed = InterventionPlan::none().with(Intervention::zero(address))?;
        arms.push(("Z", InterventionKind::Zero, vec![0.0; HIDDEN], zeroed));

        for (arm, kind, injected, interventions) in &arms {
            let run = run_arm(protocol, row, interventions, plan, ops, backend)?;
            if !landed(protocol, &run, position, *kind, injected) {
                return Err(format!("arm {arm} did not land once: {}", row.edge_id).into());
            }
            record[*arm] = arm_json(&run, ops, backend, selected)?;
        }
        writeln!(out, "{record}")?;
        eprintln!("replay {}/{}", i + 1, protocol.rows.len());
    }
    out.flush()?;
    drop(out);
    complete(output, manifest, &lines)
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let stage = args.first().map(String::as_str).unwrap_or("");
    if !matches!(stage, "census" | "replay") || args.len() != 3 {
        return Err("Usage: gwsgbridge1 census PROTOCOL OUTPUT | replay PROTOCOL OUTPUT".into());
    }
    let protocol_path = Path::new(&args[1]);
    let value: Value = serde_json::from_slice(&std::fs::read(protocol_path)?)?;
    let protocol = parse_protocol(&value)?;
    let executable = file_sha(&std::env::current_exe()?)?;

    // The lock: interventions run only on a protocol sealed to this binary.
    let sealed = value["status"] == "sealed";
    if stage == "replay" && !(sealed && value["executable_sha256"] == executable.as_str()) {
        return Err("replay requires a protocol sealed to this executable".into());
    }
    if stage == "census" && value["status"] != "draft" {
        return Err("the census runs on a draft protocol, before the seal".into());
    }
    if sealed {
        // The seal names the container's index files and the protocol
        // document; a replay runs only against the ones it bound.
        let root = Path::new(value["container"].as_str().ok_or("container absent")?);
        let identity = value["container_identity"]
            .as_object()
            .ok_or("container identity absent")?;
        if identity.is_empty() {
            return Err("container identity is empty".into());
        }
        for (name, bound) in identity {
            if bound != file_sha(&root.join(name))?.as_str() {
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
    let input = Path::new(value["input"]["path"].as_str().ok_or("input path absent")?);
    if value["input"]["sha256"] != file_sha(input)?.as_str() {
        return Err("frozen input changed".into());
    }

    let container = Path::new(value["container"].as_str().ok_or("container absent")?);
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
    if plan.layers.len() != LAYERS || ops.hidden() != HIDDEN || protocol.read_layer >= LAYERS {
        return Err("model geometry changed".into());
    }
    let selected = ops.select_output_head(&protocol.candidates)?;

    let output = Path::new(&args[2]);
    std::fs::create_dir(output)?;
    let manifest = json!({
        "schema": "larql.gwsgbridge1.manifest.v1",
        "stage": stage,
        "protocol_sha256": file_sha(protocol_path)?,
        "executable_sha256": executable,
        "plan_sha256": plan_sha,
        "rows": protocol.rows.len(),
    });
    if stage == "census" {
        return census(
            &protocol, output, manifest, &plan, &ops, &backend, &selected,
        );
    }
    let census_path = Path::new(
        value["natural_census"]["path"]
            .as_str()
            .ok_or("census path absent")?,
    );
    if value["natural_census"]["sha256"] != file_sha(census_path)?.as_str() {
        return Err("bound census changed".into());
    }
    replay(
        &protocol,
        census_path,
        output,
        manifest,
        &plan,
        &ops,
        &backend,
        &selected,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn protocol_json() -> Value {
        json!({
            "schema": SCHEMA,
            "status": "draft",
            "address": {"layer": 23, "site": "ffn"},
            "read": {"layer": 24, "head": 1},
            "continuation_tokens": 8,
            "permutation": (0..HIDDEN).rev().collect::<Vec<_>>(),
            "candidate_token_ids": [5, 9],
            "rows": [{
                "edge_id": "a",
                "token_ids": [2, 7, 9],
                "donors": {"R": "a", "E": "a", "X": "a"},
            }],
        })
    }

    #[test]
    fn argmax_takes_the_lowest_index_on_a_tie_and_refuses_non_finite() {
        assert_eq!(argmax(&[0.0, 3.0, 3.0, -1.0]).unwrap(), 1);
        assert!(argmax(&[0.0, f32::NAN]).is_err());
        assert!(argmax(&[]).is_err());
    }

    #[test]
    fn permute_reads_through_the_order_and_refuses_a_width_mismatch() {
        assert_eq!(
            permute(&[1.0, 2.0, 3.0], &[2, 0, 1]).unwrap(),
            vec![3.0, 1.0, 2.0]
        );
        assert!(permute(&[1.0, 2.0], &[0]).is_err());
    }

    #[test]
    fn logit_hashes_distinguish_bit_patterns_not_values() {
        assert_ne!(logits_sha(&[0.0]), logits_sha(&[-0.0]));
        assert_eq!(logits_sha(&[1.5, 2.5]), logits_sha(&[1.5, 2.5]));
    }

    fn run_with(carrier: Vec<f32>, firings: Vec<Firing>) -> ArmRun {
        ArmRun {
            continuation: Vec::new(),
            logit_hashes: Vec::new(),
            first_logits: Vec::new(),
            carrier,
            after_read: Vec::new(),
            read_weights: Vec::new(),
            read_source_start: 0,
            firings,
        }
    }

    #[test]
    fn an_arm_lands_only_with_its_one_registered_firing_and_the_injected_bits() {
        let protocol = parse_protocol(&protocol_json()).unwrap();
        let fired = Firing {
            layer: 23,
            site: SublayerSite::Ffn,
            position: 2,
            kind: InterventionKind::Replace,
        };
        let injected = [1.0_f32, 0.0];
        let replace = InterventionKind::Replace;
        let ok = run_with(injected.to_vec(), vec![fired]);
        assert!(landed(&protocol, &ok, 2, replace, &injected));

        // Fired, but the carrier is not the injected vector.
        let unwritten = run_with(vec![1.0, -0.0], vec![fired]);
        assert!(!landed(&protocol, &unwritten, 2, replace, &injected));
        // The right vector with no firing, two firings, or a firing elsewhere.
        assert!(!landed(
            &protocol,
            &run_with(injected.to_vec(), vec![]),
            2,
            replace,
            &injected
        ));
        let twice = run_with(injected.to_vec(), vec![fired, fired]);
        assert!(!landed(&protocol, &twice, 2, replace, &injected));
        assert!(!landed(&protocol, &ok, 1, replace, &injected));
        assert!(!landed(
            &protocol,
            &ok,
            2,
            InterventionKind::Zero,
            &injected
        ));
        let other_site = Firing {
            site: SublayerSite::Attention,
            ..fired
        };
        let wrong = run_with(injected.to_vec(), vec![other_site]);
        assert!(!landed(&protocol, &wrong, 2, replace, &injected));
    }

    #[test]
    fn a_protocol_parses_and_its_refusals_name_the_field() {
        let protocol = parse_protocol(&protocol_json()).unwrap();
        assert_eq!(
            (
                protocol.patch_layer,
                protocol.read_layer,
                protocol.read_head
            ),
            (23, 24, 1)
        );
        assert_eq!(protocol.rows[0].tokens, vec![2, 7, 9]);
        assert_eq!(protocol.rows[0].donors["X"], "a");

        let mut wrong_site = protocol_json();
        wrong_site["address"]["site"] = json!("attention");
        assert!(parse_protocol(&wrong_site).is_err());

        let mut short = protocol_json();
        short["permutation"] = json!([0, 1]);
        assert!(parse_protocol(&short).is_err());

        let mut no_donor = protocol_json();
        no_donor["rows"][0]["donors"] = json!({"R": "a"});
        assert!(parse_protocol(&no_donor).is_err());
    }
}
