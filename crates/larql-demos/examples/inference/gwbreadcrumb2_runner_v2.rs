//! GW-BREADCRUMB-2 production runner, v2.
//!
//! v2 differs from the stage-0 runner only in plan shapes. A target declares
//! `subject_arms`: `true` (full: donors B, B2, C, C2, B_s, B2_s, C_s; all 20
//! arms) or `false` (primary-only: donors B, B2, C, C2 exactly; the six W-in
//! and L26-in arms and the five identity arms, 11 in all; its subject arms are
//! unavailable). Any other combination refuses. Execution, gates and records
//! are unchanged: a full target's record is byte-identical to v1's.
//!
//! Executes the frozen interventions for every target of a plan and writes one
//! record per target. It refuses — exits non-zero, writes no manifest — on any
//! plan fault (checked before the model is loaded) and on any execution-
//! integrity failure: landing, provenance, locality, identity replay, natural
//! replay, or a donor carrier that differs from a declared hash. Only a run
//! that completes writes its manifest.
//!
//! Usage: gwbreadcrumb2_runner PLAN.json OUT.jsonl
//!   writes OUT.jsonl.partial while running, then OUT.jsonl and
//!   OUT.jsonl.manifest.json on completion.
use std::collections::{BTreeMap, BTreeSet};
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
    kv::{KvState, RowKvState},
    operands::OperandStore,
    prepared::{ExecutionSlice, PreparedOperands},
    production::ProductionBackend,
};
use larql_vindex::format::vindex3::opplan::{plan_component_ops, ComponentOpPlan};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

const PLAN_SCHEMA: &str = "larql.gwbreadcrumb2.runner-plan.v1";
const HEAD: [u32; 4] = [2, 818, 2891, 529];
const IS: u32 = 563;
const LOCATED_IN: [u32; 2] = [5628, 528];
const SINGLE_LAYER: usize = 26;
const ROLES: [&str; 7] = ["B", "B2", "C", "C2", "B_s", "B2_s", "C_s"];
const SUBJECT_ROLES: [&str; 3] = ["B_s", "B2_s", "C_s"];

fn refuse<T>(reason: impl Into<String>) -> Result<T> {
    Err(format!("REFUSED: {}", reason.into()).into())
}

// ── execution ─────────────────────────────────────────────────────────────

#[derive(Default)]
struct Carriers {
    ffn: BTreeMap<(usize, usize), (Vec<f32>, usize)>,
    scaled: usize,
}

impl StepObserver for Carriers {
    fn event(&mut self, _: StepEvent) {}
    fn carrier_write(&mut self, record: CarrierWriteRecord<'_>) {
        if record.site == SublayerSite::Ffn {
            let e = self.ffn.entry((record.layer, record.position)).or_default();
            e.0 = record.after.to_vec();
            e.1 += 1;
        }
        if record.layer_scale.is_some() {
            self.scaled += 1;
        }
    }
}

struct Run {
    carriers: Carriers,
    firings: usize,
    step_logit_sha: Vec<String>,
    last_logits: Vec<f32>,
    keys: Vec<Vec<Vec<f32>>>,
    values: Vec<Vec<Vec<f32>>>,
}

impl Run {
    fn kv_equal(&self, other: &Run, layer: usize, position: usize) -> bool {
        self.keys[layer][position] == other.keys[layer][position]
            && self.values[layer][position] == other.values[layer][position]
    }
    fn kv_sha(&self, layer: usize, position: usize) -> String {
        let mut d = Sha256::new();
        for v in &self.keys[layer][position] {
            d.update(v.to_bits().to_le_bytes());
        }
        for v in &self.values[layer][position] {
            d.update(v.to_bits().to_le_bytes());
        }
        format!("sha256:{:x}", d.finalize())
    }
}

struct Model {
    plan: ComponentOpPlan,
    ops: PreparedOperands,
    backend: ProductionBackend,
    layers: usize,
}

fn logits_sha(logits: &[f32]) -> String {
    let mut d = Sha256::new();
    for v in logits {
        d.update(v.to_bits().to_le_bytes());
    }
    format!("sha256:{:x}", d.finalize())
}

fn execute(model: &Model, tokens: &[u32], plan: &InterventionPlan) -> Result<Run> {
    let mut carriers = Carriers::default();
    let mut kv = RowKvState::default();
    let (mut firings, mut step_logit_sha, mut last_logits) = (0, Vec::new(), Vec::new());
    {
        let mut session =
            DecodeSession::over_prepared(&model.plan, &model.ops, &model.backend, &mut kv)?;
        let none = HeadInterventionPlan::none();
        for &t in tokens {
            let out = session.step_intervened(t, &mut carriers, plan, &none)?;
            firings += out.firings.len();
            let logits = out.logits.ok_or("a step returned no logits")?;
            step_logit_sha.push(logits_sha(&logits));
            last_logits = logits;
        }
    }
    if carriers.scaled != 0 {
        return refuse("a carrier write carried a layer scale");
    }
    let (mut keys, mut values) = (Vec::new(), Vec::new());
    for layer in 0..model.layers {
        kv.prepare_layer(layer);
        let (k, v) = kv.rows(layer).to_owned_rows();
        keys.push(k);
        values.push(v);
    }
    Ok(Run { carriers, firings, step_logit_sha, last_logits, keys, values })
}

/// Candidate logits, the full-vocabulary log-normaliser, the greedy token.
fn readout(run: &Run, candidates: &[u32]) -> Result<Value> {
    let l = &run.last_logits;
    let mut best = 0usize;
    for (i, v) in l.iter().enumerate() {
        if *v > l[best] {
            best = i;
        }
    }
    let max = l[best] as f64;
    let lse = max + l.iter().map(|v| (*v as f64 - max).exp()).sum::<f64>().ln();
    let cand: Vec<f64> = candidates
        .iter()
        .map(|&c| l.get(c as usize).map(|v| *v as f64).ok_or("candidate id out of vocabulary"))
        .collect::<std::result::Result<_, _>>()?;
    Ok(json!({"candidate_logits": cand, "log_normalizer": lse, "next": best,
              "next_logit_sha256": run.step_logit_sha.last()}))
}

// ── plan ──────────────────────────────────────────────────────────────────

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

#[derive(Clone)]
struct Donor {
    code: String,
    prompt: Vec<u32>,
    expected: Option<BTreeMap<String, String>>,
}

struct Target {
    code: String,
    prompt: Vec<u32>,
    path: Vec<u32>,
    subject: bool,
    donors: BTreeMap<String, Donor>,
}

#[derive(Clone, Copy, PartialEq)]
enum Source {
    Natural,
    Donor(&'static str),
}

struct Arm {
    name: String,
    // (position, source); `single` replaces only SINGLE_LAYER at the position.
    replace: Vec<(usize, Source)>,
    single: bool,
    identity: bool,
    donor_role: Option<&'static str>,
}

/// Every arm the frozen protocol runs, for a target of prompt length n.
fn arms(n: usize) -> Vec<Arm> {
    let p0 = n - 1;
    let p1 = n;
    let p2 = n + 1;
    let subject: Vec<usize> = (4..n - 1).collect();
    let mut out = Vec::new();
    let with = |positions: &[usize], s: Source| -> Vec<(usize, Source)> {
        positions.iter().map(|&p| (p, s)).collect()
    };
    for (suffix, role) in [("T", "B"), ("T2", "B2"), ("K", "C"), ("K2", "C2")] {
        out.push(Arm { name: format!("W-in-{suffix}"), replace: with(&[p2], Source::Donor(role)),
                       single: false, identity: false, donor_role: Some(role) });
    }
    for (suffix, role) in [("T", "B"), ("K", "C")] {
        out.push(Arm { name: format!("L26-in-{suffix}"), replace: with(&[p2], Source::Donor(role)),
                       single: true, identity: false, donor_role: Some(role) });
    }
    for (suffix, role) in [("T", "B_s"), ("T2", "B2_s"), ("K", "C_s")] {
        let d = Source::Donor(role);
        out.push(Arm { name: format!("W-subject-{suffix}"), replace: with(&subject, d),
                       single: false, identity: false, donor_role: Some(role) });
        let mut clamp = with(&subject, d);
        clamp.extend(with(&[p0, p1, p2], Source::Natural));
        out.push(Arm { name: format!("W-sclamp-{suffix}"), replace: clamp,
                       single: false, identity: false, donor_role: Some(role) });
        let mut comb = with(&subject, d);
        comb.push((p2, d));
        out.push(Arm { name: format!("W-comb-{suffix}"), replace: comb,
                       single: false, identity: false, donor_role: Some(role) });
    }
    let nat = Source::Natural;
    let mut sclamp = with(&subject, nat);
    sclamp.extend(with(&[p0, p1, p2], nat));
    let mut comb = with(&subject, nat);
    comb.push((p2, nat));
    for (name, replace, single) in [
        ("I-in", with(&[p2], nat), false),
        ("I-subject", with(&subject, nat), false),
        ("I-sclamp", sclamp, false),
        ("I-comb", comb, false),
        ("I-L26", with(&[p2], nat), true),
    ] {
        out.push(Arm { name: name.to_string(), replace, single, identity: true, donor_role: None });
    }
    out
}

/// The arms a target of shape `subject` runs: all of them, or (primary-only)
/// every arm whose donor is not a subject-arm donor.
fn arms_for(n: usize, subject: bool) -> Vec<Arm> {
    arms(n).into_iter()
        .filter(|a| subject || !a.donor_role.is_some_and(|r| SUBJECT_ROLES.contains(&r)))
        .collect()
}

fn arm_names(n: usize, subject: bool) -> BTreeSet<String> {
    arms_for(n, subject).into_iter().map(|a| a.name).collect()
}

/// Every plan fault, before the model is loaded.
fn load_plan(path: &str) -> Result<(Value, Vec<Target>, Vec<u32>)> {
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
    let candidates = ids(&plan["candidate_token_ids"], "candidate_token_ids")?;
    if candidates.is_empty() || candidates.iter().collect::<BTreeSet<_>>().len() != candidates.len() {
        return refuse("candidate_token_ids empty or repeated");
    }
    let list = match plan["targets"].as_array() {
        Some(t) if !t.is_empty() => t,
        _ => return refuse("plan has no targets"),
    };
    let mut targets = Vec::new();
    let mut seen = BTreeSet::new();
    for t in list {
        let code = match t["code"].as_str() {
            Some(c) => c.to_string(),
            None => return refuse("a target has no code"),
        };
        if !seen.insert(code.clone()) {
            return refuse(format!("{code}: target repeated"));
        }
        let prompt = ids(&t["token_ids"], &format!("{code} token_ids"))?;
        let n = prompt.len();
        if n < 6 || prompt[..4] != HEAD {
            return refuse(format!("{code}: template head"));
        }
        if prompt[n - 1] != IS {
            return refuse(format!("{code}: P0 is not ' is'"));
        }
        let path = ids(&t["path"], &format!("{code} path"))?;
        if path.len() < 4 || path[..2] != LOCATED_IN {
            return refuse(format!("{code}: path does not begin ' located in' with k >= 1"));
        }
        let subject = match t["subject_arms"].as_bool() {
            Some(b) => b,
            None => return refuse(format!("{code}: subject_arms availability flag missing or not boolean")),
        };
        let declared_list: Vec<String> = match t["arms"].as_array() {
            Some(a) => a.iter().map(|x| x.as_str().map(String::from).ok_or("arm name"))
                .collect::<std::result::Result<_, _>>()?,
            None => return refuse(format!("{code}: no arm list")),
        };
        let declared: BTreeSet<String> = declared_list.iter().cloned().collect();
        if declared.len() != declared_list.len() || declared != arm_names(n, subject) {
            return refuse(format!("{code}: arm list is not the protocol's set for its shape"));
        }
        let roles: Vec<&str> = if subject { ROLES.to_vec() } else { ROLES[..4].to_vec() };
        match t["donors"].as_object() {
            Some(m) => {
                for k in m.keys() {
                    if !roles.contains(&k.as_str()) {
                        return refuse(format!("{code}: unexpected donor {k} for its shape"));
                    }
                }
            }
            None => return refuse(format!("{code}: no donor map")),
        }
        let mut donors = BTreeMap::new();
        for role in roles {
            let d = &t["donors"][role];
            let dcode = match d["code"].as_str() {
                Some(c) => c.to_string(),
                None => return refuse(format!("{code}: donor {role} missing")),
            };
            let dp = ids(&d["token_ids"], &format!("{code} donor {role}"))?;
            if dp.len() != n {
                return refuse(format!("{code}: donor {role} prompt length differs"));
            }
            if dp[..4] != HEAD || dp[n - 1] != IS {
                return refuse(format!("{code}: donor {role} coordinates"));
            }
            if dcode == code {
                return refuse(format!("{code}: donor {role} is the target"));
            }
            let expected = match &d["expected_carrier_sha256"] {
                Value::Null => None,
                Value::Object(m) => Some(
                    m.iter()
                        .map(|(k, v)| match v.as_str() {
                            Some(s) => Ok((k.clone(), s.to_string())),
                            None => refuse(format!("{code}: donor {role} expected hash")),
                        })
                        .collect::<Result<BTreeMap<_, _>>>()?,
                ),
                _ => return refuse(format!("{code}: donor {role} expected hashes malformed")),
            };
            donors.insert(role.to_string(), Donor { code: dcode, prompt: dp, expected });
        }
        targets.push(Target { code, prompt, path, subject, donors });
    }
    Ok((plan, targets, candidates))
}

// ── one target ────────────────────────────────────────────────────────────

fn plan_for(model: &Model, arm: &Arm, natural: &Run, donors: &BTreeMap<String, Run>)
    -> Result<(InterventionPlan, Vec<((usize, usize), String)>)> {
    let mut plan = InterventionPlan::none();
    let mut injected = Vec::new();
    for &(position, source) in &arm.replace {
        let src = match source {
            Source::Natural => natural,
            Source::Donor(role) => &donors[role],
        };
        let layers: Vec<usize> = if arm.single { vec![SINGLE_LAYER] } else { (0..model.layers).collect() };
        for layer in layers {
            let vector = match src.carriers.ffn.get(&(layer, position)) {
                Some(c) => c.0.clone(),
                None => return refuse(format!("{}: source carrier absent at {layer}|{position}", arm.name)),
            };
            let sha = vector_sha256(&vector);
            let provenance = VectorProvenance::Captured {
                run_id: arm.name.clone(), layer, site: SublayerSite::Ffn, position, sha256: sha.clone(),
            };
            plan = plan.with(Intervention::replace(
                Address::new(layer, SublayerSite::Ffn, [position])?, vector, provenance)?)?;
            injected.push(((layer, position), sha));
        }
    }
    Ok((plan, injected))
}

fn run_target(model: &Model, t: &Target, candidates: &[u32]) -> Result<Value> {
    let n = t.prompt.len();
    let mut forced = t.prompt.clone();
    forced.extend_from_slice(&t.path[..t.path.len() - 1]);
    let natural = execute(model, &forced, &InterventionPlan::none())?;
    let replay = execute(model, &forced, &InterventionPlan::none())?;
    if natural.step_logit_sha != replay.step_logit_sha || natural.keys != replay.keys
        || natural.values != replay.values {
        return refuse(format!("{}: natural replay is not bit-identical", t.code));
    }
    if natural.firings != 0 {
        return refuse(format!("{}: the natural run reported a firing", t.code));
    }
    // Donor captures: each donor's prompt and ' located in'.
    let mut donor_runs = BTreeMap::new();
    let mut donor_records = serde_json::Map::new();
    for (role, d) in &t.donors {
        let mut tokens = d.prompt.clone();
        tokens.extend_from_slice(&LOCATED_IN);
        let run = execute(model, &tokens, &InterventionPlan::none())?;
        let mut carriers = serde_json::Map::new();
        for layer in 0..model.layers {
            for position in 4..n + 2 {
                let c = run.carriers.ffn.get(&(layer, position)).ok_or("donor carrier absent")?;
                carriers.insert(format!("{layer}|{position}"), json!(vector_sha256(&c.0)));
            }
        }
        if let Some(expected) = &d.expected {
            for (k, v) in expected {
                if carriers.get(k).and_then(Value::as_str) != Some(v.as_str()) {
                    return refuse(format!("{}: donor {role} carrier {k} differs from its declared hash", t.code));
                }
            }
        }
        donor_records.insert(role.clone(), json!({"code": d.code, "carriers": carriers}));
        donor_runs.insert(role.clone(), run);
    }
    let mut arm_records = serde_json::Map::new();
    for arm in arms_for(n, t.subject) {
        let (plan, injected) = plan_for(model, &arm, &natural, &donor_runs)?;
        let run = execute(model, &forced, &plan)?;
        // Landing: one firing per address; the carrier there is the injected one.
        if run.firings != injected.len() {
            return refuse(format!("{} {}: {} firings for {} addresses", t.code, arm.name,
                                  run.firings, injected.len()));
        }
        for ((layer, position), sha) in &injected {
            match run.carriers.ffn.get(&(*layer, *position)) {
                Some((v, 1)) if vector_sha256(v) == *sha => {}
                _ => return refuse(format!("{} {}: landing at {layer}|{position}", t.code, arm.name)),
            }
        }
        // Locality: every position before the first replaced one is untouched.
        let first = arm.replace.iter().map(|r| r.0).min().ok_or("arm with no positions")?;
        for layer in 0..model.layers {
            for position in 0..first {
                if !run.kv_equal(&natural, layer, position) {
                    return refuse(format!("{} {}: earlier position {position} changed", t.code, arm.name));
                }
            }
        }
        // Provenance at every replaced position.
        let mut kv_hashes = serde_json::Map::new();
        for &(position, source) in &arm.replace {
            let src = match source {
                Source::Natural => &natural,
                Source::Donor(role) => &donor_runs[role],
            };
            for layer in 0..model.layers {
                let (eq_src, eq_tgt) = (run.kv_equal(src, layer, position), run.kv_equal(&natural, layer, position));
                let ok = if arm.single {
                    if layer <= SINGLE_LAYER { eq_tgt } else if layer == SINGLE_LAYER + 1 { eq_src } else { true }
                } else if source == Source::Natural {
                    eq_tgt
                } else if layer == 0 {
                    eq_tgt
                } else {
                    eq_src
                };
                if !ok {
                    return refuse(format!("{} {}: provenance at {layer}|{position}", t.code, arm.name));
                }
                kv_hashes.insert(format!("{layer}|{position}"), json!(run.kv_sha(layer, position)));
            }
        }
        let mut record = json!({"replacements": injected.len(), "firings": run.firings,
                                "carriers": injected.iter().map(|((l, p), s)| (format!("{l}|{p}"), json!(s)))
                                    .collect::<serde_json::Map<_, _>>(),
                                "kv_sha256": kv_hashes, "readout": readout(&run, candidates)?,
                                "donor_role": arm.donor_role});
        if arm.identity {
            if run.step_logit_sha != natural.step_logit_sha || run.keys != natural.keys
                || run.values != natural.values {
                return refuse(format!("{} {}: identity is not bit-identical", t.code, arm.name));
            }
            record["identity_bit_exact"] = json!(true);
        }
        arm_records.insert(arm.name.clone(), record);
    }
    Ok(json!({"code": t.code, "n": n, "forced_tokens": forced.len(),
              "natural": {"readout": readout(&natural, candidates)?,
                          "step_logit_sha256": natural.step_logit_sha, "replay_bit_exact": true},
              "donors": donor_records, "arms": arm_records}))
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 2 {
        return Err("Usage: gwbreadcrumb2_runner PLAN.json OUT.jsonl".into());
    }
    let (plan_json, targets, candidates) = load_plan(&args[0])?;
    let out_path = &args[1];
    if Path::new(out_path).exists() {
        return refuse("output exists; a run never overwrites");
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
    let model = Model { plan, ops, backend, layers };
    let partial = format!("{out_path}.partial");
    let mut out = File::options().write(true).create_new(true).open(&partial)?;
    for t in &targets {
        let record = run_target(&model, t, &candidates)?;
        writeln!(out, "{record}")?;
        eprintln!("ran {}", t.code);
    }
    drop(out);
    std::fs::rename(&partial, out_path)?;
    let bytes = std::fs::read(out_path)?;
    let manifest = json!({
        "schema": "larql.gwbreadcrumb2.runner-manifest.v1", "status": "complete",
        "plan_sha256": format!("sha256:{:x}", Sha256::digest(std::fs::read(&args[0])?)),
        "output_sha256": format!("sha256:{:x}", Sha256::digest(&bytes)),
        "targets": targets.len(), "layers": layers,
    });
    std::fs::write(format!("{out_path}.manifest.json"), serde_json::to_vec_pretty(&manifest)?)?;
    Ok(())
}
