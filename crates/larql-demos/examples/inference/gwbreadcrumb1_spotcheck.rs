//! GW-BREADCRUMB-1 spot check: re-executes the teacher-forced transplants of a
//! few sealed targets in a second executable and prints, for each, the firing
//! receipts and the carrier found at the address.
//!
//! It is not the registered runner and decides nothing. It exists because the
//! runner checks landing in-process and writes no receipt. Written
//! separately from the runner on purpose; it shares no code with it.
//!
//! Usage: gwbreadcrumb1_spotcheck SEALED_PROTOCOL OUT.jsonl CODE [CODE ...]
use std::collections::BTreeMap;
use std::error::Error;
use std::fs::File;
use std::io::Write;
use std::path::Path;

use larql_inference::vindex3::{CarrierWriteRecord, StepEvent, StepObserver, SublayerSite};
use larql_vindex::format::vindex3::inspect::inspect_container;
use larql_vindex::format::vindex3::opplan::exec::{
    decode::DecodeSession,
    intervene::{vector_sha256, Address, Intervention, InterventionPlan, VectorProvenance},
    intervene_heads::HeadInterventionPlan,
    kv::RowKvState,
    operands::OperandStore,
    prepared::{ExecutionSlice, PreparedOperands},
    production::ProductionBackend,
};
use larql_vindex::format::vindex3::opplan::{plan_component_ops, ComponentOpPlan};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

/// Every FFN-output carrier seen, keyed by (layer, position), with how many
/// times that address was written.
#[derive(Default)]
struct Seen {
    carriers: BTreeMap<(usize, usize), (Vec<f32>, usize)>,
}

impl StepObserver for Seen {
    fn event(&mut self, _: StepEvent) {}
    fn carrier_write(&mut self, record: CarrierWriteRecord<'_>) {
        if record.site == SublayerSite::Ffn {
            let entry = self
                .carriers
                .entry((record.layer, record.position))
                .or_insert_with(|| (Vec::new(), 0));
            entry.0 = record.after.to_vec();
            entry.1 += 1;
        }
    }
}

struct Model {
    plan: ComponentOpPlan,
    ops: PreparedOperands,
    backend: ProductionBackend,
}

/// Feed `tokens` under `interventions`; return what was seen, the firings as
/// JSON, the greedy next token and the hash of the logits that chose it.
fn feed(
    model: &Model,
    tokens: &[u32],
    interventions: &InterventionPlan,
) -> Result<(Seen, Vec<Value>, u32, String)> {
    let mut seen = Seen::default();
    let mut kv = RowKvState::default();
    let mut session =
        DecodeSession::over_prepared(&model.plan, &model.ops, &model.backend, &mut kv)?;
    let none = HeadInterventionPlan::none();
    let mut firings = Vec::new();
    let mut logits = None;
    for &token in tokens {
        let out = session.step_intervened(token, &mut seen, interventions, &none)?;
        for f in out.firings {
            firings.push(json!({"layer": f.layer, "site": format!("{:?}", f.site),
                                "position": f.position, "kind": format!("{:?}", f.kind)}));
        }
        logits = out.logits;
    }
    let logits = logits.ok_or("no logits")?;
    let mut best = 0;
    for (i, v) in logits.iter().enumerate() {
        if *v > logits[best] {
            best = i;
        }
    }
    let mut digest = Sha256::new();
    for v in &logits {
        digest.update(v.to_bits().to_le_bytes());
    }
    Ok((
        seen,
        firings,
        best as u32,
        format!("sha256:{:x}", digest.finalize()),
    ))
}

fn ids(value: &Value) -> Result<Vec<u32>> {
    value
        .as_array()
        .ok_or("token list absent")?
        .iter()
        .map(|t| t.as_u64().map(|t| t as u32).ok_or_else(|| "bad token".into()))
        .collect()
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() < 3 {
        return Err("Usage: gwbreadcrumb1_spotcheck SEALED OUT CODE [CODE ...]".into());
    }
    let sealed: Value = serde_json::from_slice(&std::fs::read(&args[0])?)?;
    if sealed["status"] != "sealed" {
        return Err("not a sealed protocol".into());
    }
    let container = Path::new(sealed["container"].as_str().ok_or("container absent")?);
    let inspection = inspect_container(container, true)?;
    let outcome = plan_component_ops(&inspection, container, "target")?;
    let plan = outcome.plan.ok_or("plan absent")?;
    let store = OperandStore::open(container, &inspection)?;
    let backend = ProductionBackend::new();
    let ops = PreparedOperands::load(&plan, &store, &backend, ExecutionSlice::Full)?;
    let model = Model { plan, ops, backend };

    let mut prompts = BTreeMap::new();
    for region in sealed["regions"].as_array().ok_or("regions absent")? {
        prompts.insert(
            region["code"].as_str().ok_or("code absent")?.to_string(),
            ids(&region["token_ids"])?,
        );
    }
    let layers: Vec<usize> = ids(&sealed["address"]["layers"])?
        .into_iter()
        .map(|l| l as usize)
        .collect();
    let mut out = File::options().write(true).create_new(true).open(&args[1])?;
    for code in &args[2..] {
        let target = sealed["targets"]
            .as_array()
            .ok_or("targets absent")?
            .iter()
            .find(|t| t["code"] == code.as_str())
            .ok_or_else(|| format!("{code} is not a sealed target"))?;
        let prompt = &prompts[code];
        let n = prompt.len();
        // The sealed path ends with the country; everything before it is forced.
        let path = ids(&target["path"])?;
        let mut forced = prompt.clone();
        forced.extend_from_slice(&path[..path.len() - 1]);
        for (arm, site, role, offset) in [
            ("T-in", "in", "b", 2_usize),
            ("K-in", "in", "c", 2),
            ("T-0", "is", "b", 0),
            ("K-0", "is", "c", 0),
        ] {
            let donor = target[role].as_str().ok_or("donor absent")?;
            let donor_prompt = &prompts[donor];
            // The donor's own unmodified run: its prompt and the two prefix tokens.
            let mut donor_tokens = donor_prompt.clone();
            donor_tokens.extend_from_slice(&path[..2]);
            let (donor_seen, _, _, _) = feed(&model, &donor_tokens, &InterventionPlan::none())?;
            let position = n - 1 + offset;
            for &layer in &layers {
                let vector = donor_seen
                    .carriers
                    .get(&(layer, donor_prompt.len() - 1 + offset))
                    .ok_or("donor carrier absent")?
                    .0
                    .clone();
                let injected = vector_sha256(&vector);
                let address = Address::new(layer, SublayerSite::Ffn, [position])?;
                let provenance = VectorProvenance::Captured {
                    run_id: donor.to_string(),
                    layer,
                    site: SublayerSite::Ffn,
                    position,
                    sha256: injected.clone(),
                };
                let interventions = InterventionPlan::none()
                    .with(Intervention::replace(address, vector, provenance)?)?;
                let (seen, firings, next, logit_sha) = feed(&model, &forced, &interventions)?;
                let at = seen
                    .carriers
                    .get(&(layer, position))
                    .ok_or("address not written")?;
                writeln!(
                    out,
                    "{}",
                    json!({
                        "code": code, "arm": arm, "site": site, "layer": layer,
                        "position": position, "prompt_tokens": n,
                        "donor": donor, "donor_prompt_tokens": donor_prompt.len(),
                        "injected_sha256": injected,
                        "carrier_at_address_sha256": vector_sha256(&at.0),
                        "writes_at_address": at.1,
                        "firings": firings,
                        "answer_position": forced.len() - 1,
                        "next": next, "next_logit_sha256": logit_sha,
                    })
                )?;
            }
        }
        eprintln!("checked {code}");
    }
    Ok(())
}
