//! GW-BREADCRUMB-2 natural baseline (stage B and development baseline).
//!
//! Natural inference only. It has no intervention, no donor and no
//! comparison: every step passes `InterventionPlan::none()`. For every region
//! of a plan it teacher-forces the prompt, then continues greedily for
//! `CONTINUATION` tokens, as GW-BREADCRUMB-1's baseline did. It records:
//!
//! - the continuation;
//! - one logit hash per executed step (every prompt token and every fed
//!   greedy token), in the runner's encoding;
//! - the coordinates: prompt length, the ` located` and ` in` positions when
//!   the continuation begins ` located in`, and the first candidate token
//!   within `HORIZON` tokens after ` in` (its continuation index and absolute
//!   position);
//! - at that answer position, the readout of the logits that chose it, in
//!   the runner's format: candidate logits, the full-vocabulary
//!   log-normaliser (vocabulary order), the greedy token and its logit hash.
//!
//! It does not decide eligibility: rules 1–4 are applied by the frozen
//! scoring code from this record.
//!
//! It refuses (exits non-zero, writes no manifest) on any plan fault, checked
//! before the model is loaded, and on a non-finite logit. A run writes
//! OUT.jsonl.partial while running, then OUT.jsonl and OUT.jsonl.manifest.json
//! only on completion; it never overwrites.
//!
//! Usage: gwbreadcrumb2_baseline PLAN.json OUT.jsonl
use std::collections::BTreeSet;
use std::error::Error;
use std::fs::File;
use std::io::Write;
use std::path::Path;

use larql_inference::vindex3::{CarrierWriteRecord, StepEvent, StepObserver};
use larql_vindex::format::vindex3::inspect::inspect_container;
use larql_vindex::format::vindex3::opplan::exec::{
    decode::DecodeSession,
    intervene::InterventionPlan,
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

const PLAN_SCHEMA: &str = "larql.gwbreadcrumb2.baseline-plan.v1";
const RECORD_SCHEMA: &str = "larql.gwbreadcrumb2.baseline-record.v1";
const HEAD: [u32; 4] = [2, 818, 2891, 529];
const IS: u32 = 563;
const LOCATED_IN: [u32; 2] = [5628, 528];
/// Greedy tokens after the prompt, as GW-BREADCRUMB-1's sealed baseline.
const CONTINUATION: usize = 14;
/// Tokens after ` in` in which the first candidate country token is sought.
const HORIZON: usize = 12;

fn refuse<T>(reason: impl Into<String>) -> Result<T> {
    Err(format!("REFUSED: {}", reason.into()).into())
}

/// Observes nothing; counts layer scales and carrier writes.
#[derive(Default)]
struct Watch {
    scaled: usize,
}

impl StepObserver for Watch {
    fn event(&mut self, _: StepEvent) {}
    fn carrier_write(&mut self, record: CarrierWriteRecord<'_>) {
        if record.layer_scale.is_some() {
            self.scaled += 1;
        }
    }
}

struct Model {
    plan: ComponentOpPlan,
    ops: PreparedOperands,
    backend: ProductionBackend,
}

/// The runner's logit hash: sha256 over the f32 bits, little-endian.
fn logits_sha(logits: &[f32]) -> String {
    let mut d = Sha256::new();
    for v in logits {
        d.update(v.to_bits().to_le_bytes());
    }
    format!("sha256:{:x}", d.finalize())
}

/// The greedy token, as GW-BREADCRUMB-1: the largest logit, the lowest index
/// on a tie. A non-finite logit refuses.
fn argmax(logits: &[f32]) -> Result<usize> {
    if logits.is_empty() {
        return refuse("empty logits");
    }
    let mut best = 0;
    for (i, v) in logits.iter().enumerate() {
        if !v.is_finite() {
            return refuse("non-finite logit");
        }
        if *v > logits[best] {
            best = i;
        }
    }
    Ok(best)
}

/// The runner's readout, computed identically: candidate logits, the
/// full-vocabulary log-normaliser summed in vocabulary order, the greedy
/// token and the hash of the logits that chose it.
fn readout(l: &[f32], candidates: &[u32]) -> Result<Value> {
    let best = argmax(l)?;
    let max = l[best] as f64;
    let lse = max + l.iter().map(|v| (*v as f64 - max).exp()).sum::<f64>().ln();
    let cand: Vec<f64> = candidates
        .iter()
        .map(|&c| l.get(c as usize).map(|v| *v as f64).ok_or("candidate id out of vocabulary"))
        .collect::<std::result::Result<_, _>>()?;
    Ok(json!({"candidate_logits": cand, "log_normalizer": lse, "next": best,
              "next_logit_sha256": logits_sha(l)}))
}

struct Region {
    code: String,
    prompt: Vec<u32>,
}

fn ids(v: &Value, what: &str) -> Result<Vec<u32>> {
    let a = match v.as_array() {
        Some(a) => a,
        None => return refuse(format!("{what}: not a token list")),
    };
    a.iter()
        .map(|t| match t.as_u64() {
            Some(x) if x <= u32::MAX as u64 => Ok(x as u32),
            _ => refuse(format!("{what}: not a token id")),
        })
        .collect()
}

/// Every plan fault, before the model is loaded.
fn load_plan(path: &str) -> Result<(Value, Vec<Region>, Vec<u32>)> {
    let plan: Value = match serde_json::from_slice(&std::fs::read(path)?) {
        Ok(v) => v,
        Err(e) => return refuse(format!("plan is not JSON: {e}")),
    };
    if plan["schema"] != PLAN_SCHEMA {
        return refuse("plan schema");
    }
    if plan["container"].as_str().is_none() {
        return refuse("plan has no container");
    }
    if plan["continuation_tokens"].as_u64() != Some(CONTINUATION as u64)
        || plan["horizon"].as_u64() != Some(HORIZON as u64)
    {
        return refuse("plan continuation_tokens or horizon differs from the baseline's");
    }
    let candidates = ids(&plan["candidate_token_ids"], "candidate_token_ids")?;
    if candidates.is_empty() || candidates.iter().collect::<BTreeSet<_>>().len() != candidates.len() {
        return refuse("candidate_token_ids empty or repeated");
    }
    let list = match plan["regions"].as_array() {
        Some(r) if !r.is_empty() => r,
        _ => return refuse("plan has no regions"),
    };
    let mut regions = Vec::new();
    let mut seen = BTreeSet::new();
    for r in list {
        let code = match r["code"].as_str() {
            Some(c) => c.to_string(),
            None => return refuse("a region has no code"),
        };
        if !seen.insert(code.clone()) {
            return refuse(format!("{code}: region repeated"));
        }
        let prompt = ids(&r["token_ids"], &format!("{code} token_ids"))?;
        let n = prompt.len();
        if n < 6 || prompt[..4] != HEAD {
            return refuse(format!("{code}: template head"));
        }
        if prompt[n - 1] != IS {
            return refuse(format!("{code}: P0 is not ' is'"));
        }
        regions.push(Region { code, prompt });
    }
    Ok((plan, regions, candidates))
}

fn run_region(model: &Model, r: &Region, candidates: &[u32]) -> Result<Value> {
    let mut watch = Watch::default();
    let mut kv = RowKvState::default();
    let none = HeadInterventionPlan::none();
    let nothing = InterventionPlan::none();
    let mut step_logit_sha = Vec::new();
    let mut continuation = Vec::with_capacity(CONTINUATION);
    let mut chooser: Vec<Vec<f32>> = Vec::with_capacity(CONTINUATION);
    let mut firings = 0usize;
    {
        let mut session = DecodeSession::over_prepared(&model.plan, &model.ops, &model.backend, &mut kv)?;
        let mut last = Vec::new();
        for &t in &r.prompt {
            let out = session.step_intervened(t, &mut watch, &nothing, &none)?;
            firings += out.firings.len();
            last = out.logits.ok_or("a step returned no logits")?;
            step_logit_sha.push(logits_sha(&last));
        }
        for step in 0..CONTINUATION {
            let token = argmax(&last)? as u32;
            continuation.push(token);
            chooser.push(std::mem::take(&mut last));
            if step + 1 < CONTINUATION {
                let out = session.step_intervened(token, &mut watch, &nothing, &none)?;
                firings += out.firings.len();
                last = out.logits.ok_or("a step returned no logits")?;
                step_logit_sha.push(logits_sha(&last));
            }
        }
    }
    if firings != 0 {
        return refuse(format!("{}: a natural run reported a firing", r.code));
    }
    if watch.scaled != 0 {
        return refuse(format!("{}: a carrier write carried a layer scale", r.code));
    }
    let n = r.prompt.len();
    let cset: BTreeSet<u32> = candidates.iter().copied().collect();
    let begins = continuation[..2] == LOCATED_IN;
    let mut answer = Value::Null;
    if begins {
        let after = &continuation[2..(2 + HORIZON).min(CONTINUATION)];
        if let Some(k) = after.iter().position(|t| cset.contains(t)) {
            let index = 2 + k;
            answer = json!({
                "k": k,
                "continuation_index": index,
                "position": n + index,
                "token": continuation[index],
                "readout": readout(&chooser[index], candidates)?,
            });
        }
    }
    Ok(json!({
        "schema": RECORD_SCHEMA,
        "code": r.code,
        "n": n,
        "prompt_tokens": r.prompt,
        "continuation": continuation,
        "step_logit_sha256": step_logit_sha,
        "coordinates": {
            "p0": n - 1,
            "begins_located_in": begins,
            "located": if begins { json!(n) } else { Value::Null },
            "in": if begins { json!(n + 1) } else { Value::Null },
        },
        "answer": answer,
    }))
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 2 {
        return Err("Usage: gwbreadcrumb2_baseline PLAN.json OUT.jsonl".into());
    }
    let (plan_json, regions, candidates) = load_plan(&args[0])?;
    let out_path = &args[1];
    let partial = format!("{out_path}.partial");
    if Path::new(out_path).exists() || Path::new(&format!("{out_path}.manifest.json")).exists() {
        return refuse("output exists; a run never overwrites");
    }
    if Path::new(&partial).exists() {
        return refuse("a partial output exists; a run never overwrites");
    }
    let container = Path::new(plan_json["container"].as_str().unwrap_or_default());
    let inspection = inspect_container(container, true)?;
    let outcome = plan_component_ops(&inspection, container, "target")?;
    let plan = outcome.plan.ok_or("plan absent")?;
    if plan.layers.iter().any(|l| l.layer_scale.is_some()) {
        return refuse("the plan declares a layer scale");
    }
    let store = OperandStore::open(container, &inspection)?;
    let backend = ProductionBackend::new();
    let ops = PreparedOperands::load(&plan, &store, &backend, ExecutionSlice::Full)?;
    let layers = plan.layers.len();
    let model = Model { plan, ops, backend };
    let mut out = File::options().write(true).create_new(true).open(&partial)?;
    for r in &regions {
        let record = run_region(&model, r, &candidates)?;
        writeln!(out, "{record}")?;
        eprintln!("ran {}", r.code);
    }
    drop(out);
    std::fs::rename(&partial, out_path)?;
    let bytes = std::fs::read(out_path)?;
    let exe = std::fs::read(std::env::current_exe()?)?;
    let manifest = json!({
        "schema": "larql.gwbreadcrumb2.baseline-manifest.v1", "status": "complete",
        "executable_sha256": format!("sha256:{:x}", Sha256::digest(&exe)),
        "plan_sha256": format!("sha256:{:x}", Sha256::digest(std::fs::read(&args[0])?)),
        "output_sha256": format!("sha256:{:x}", Sha256::digest(&bytes)),
        "regions": regions.len(), "layers": layers,
        "continuation_tokens": CONTINUATION, "horizon": HORIZON,
    });
    std::fs::write(format!("{out_path}.manifest.json"), serde_json::to_vec_pretty(&manifest)?)?;
    Ok(())
}
