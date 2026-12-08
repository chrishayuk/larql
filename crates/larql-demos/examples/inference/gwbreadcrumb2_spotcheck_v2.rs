//! GW-BREADCRUMB-2 spot check, v2: an application-level reproduction of the
//! production runner's records for named targets.
//!
//! v2 follows the target's declared shape (`subject_arms`): a primary-only
//! target is checked on its 11 arms and its four donors, and any arm in the
//! runner's record beyond the declared shape is a difference.
//!
//! Written separately from the runner and sharing none of its code: its own
//! arm table (from the protocol), its own plan reading, its own capture. It
//! shares only the VINDEX3 library, so it is a reproduction, not an
//! independent implementation. For every named target it recomputes the
//! natural run, every donor capture and every arm, and compares with the
//! runner's record: firings, the carrier at every address, the K/V hash at
//! every replaced position and layer, candidate logits, the log-normaliser,
//! the next token and its logit hash. It decides nothing.
//!
//! Usage: gwbreadcrumb2_spotcheck PLAN.json RUNNER_OUT.jsonl REPORT.json CODE [CODE ...]
use std::collections::BTreeMap;
use std::error::Error;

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
use larql_vindex::format::vindex3::opplan::plan_component_ops;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

struct Seen(BTreeMap<(usize, usize), Vec<f32>>);

impl StepObserver for Seen {
    fn event(&mut self, _: StepEvent) {}
    fn carrier_write(&mut self, r: CarrierWriteRecord<'_>) {
        if r.site == SublayerSite::Ffn {
            self.0.insert((r.layer, r.position), r.after.to_vec());
        }
    }
}

struct Pass {
    seen: Seen,
    fired: usize,
    hashes: Vec<String>,
    logits: Vec<f32>,
    kv: Vec<(Vec<Vec<f32>>, Vec<Vec<f32>>)>,
}

fn hash_f32(parts: &[&[f32]]) -> String {
    let mut d = Sha256::new();
    for p in parts {
        for v in *p {
            d.update(v.to_bits().to_le_bytes());
        }
    }
    format!("sha256:{:x}", d.finalize())
}

/// The protocol's arms, written out from its arm table: name, the positions
/// replaced and their source ("donor role" or "natural"), all layers or only
/// layer 26.
fn protocol_arms(n: usize) -> Vec<(String, Vec<(usize, String)>, bool)> {
    let (p0, p1, p2) = (n - 1, n, n + 1);
    let s: Vec<usize> = (4..=n - 2).collect();
    let at = |ps: &[usize], src: &str| ps.iter().map(|&p| (p, src.to_string())).collect::<Vec<_>>();
    let mut v = vec![
        ("W-in-T".to_string(), at(&[p2], "B"), false),
        ("W-in-T2".to_string(), at(&[p2], "B2"), false),
        ("W-in-K".to_string(), at(&[p2], "C"), false),
        ("W-in-K2".to_string(), at(&[p2], "C2"), false),
        ("L26-in-T".to_string(), at(&[p2], "B"), true),
        ("L26-in-K".to_string(), at(&[p2], "C"), true),
        ("I-in".to_string(), at(&[p2], "natural"), false),
        ("I-L26".to_string(), at(&[p2], "natural"), true),
        ("I-subject".to_string(), at(&s, "natural"), false),
    ];
    let mut sclamp_i = at(&s, "natural");
    sclamp_i.extend(at(&[p0, p1, p2], "natural"));
    v.push(("I-sclamp".to_string(), sclamp_i, false));
    let mut comb_i = at(&s, "natural");
    comb_i.extend(at(&[p2], "natural"));
    v.push(("I-comb".to_string(), comb_i, false));
    for (sfx, role) in [("T", "B_s"), ("T2", "B2_s"), ("K", "C_s")] {
        v.push((format!("W-subject-{sfx}"), at(&s, role), false));
        let mut c = at(&s, role);
        c.extend(at(&[p0, p1, p2], "natural"));
        v.push((format!("W-sclamp-{sfx}"), c, false));
        let mut m = at(&s, role);
        m.extend(at(&[p2], role));
        v.push((format!("W-comb-{sfx}"), m, false));
    }
    v
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 4 {
        return Err("Usage: gwbreadcrumb2_spotcheck PLAN RUNNER_OUT REPORT CODE [CODE ...]".into());
    }
    let plan_json: Value = serde_json::from_slice(&std::fs::read(&args[0])?)?;
    let rows: BTreeMap<String, Value> = std::fs::read_to_string(&args[1])?
        .lines()
        .map(|l| serde_json::from_str::<Value>(l).map(|v| (v["code"].as_str().unwrap_or("").to_string(), v)))
        .collect::<std::result::Result<_, _>>()?;
    let toks = |v: &Value| -> Vec<u32> {
        v.as_array().map(|a| a.iter().filter_map(|x| x.as_u64()).map(|x| x as u32).collect())
            .unwrap_or_default()
    };
    let candidates = toks(&plan_json["candidate_token_ids"]);
    let container = std::path::PathBuf::from(plan_json["container"].as_str().ok_or("container")?);
    let inspection = inspect_container(&container, true)?;
    let cplan = plan_component_ops(&inspection, &container, "target")?.plan.ok_or("plan")?;
    let store = OperandStore::open(&container, &inspection)?;
    let backend = ProductionBackend::new();
    let ops = PreparedOperands::load(&cplan, &store, &backend, ExecutionSlice::Full)?;
    let depth = cplan.layers.len();

    let pass = |tokens: &[u32], iv: &InterventionPlan| -> Result<Pass> {
        let mut seen = Seen(BTreeMap::new());
        let mut kv = RowKvState::default();
        let (mut fired, mut hashes, mut logits) = (0, Vec::new(), Vec::new());
        {
            let mut sess = DecodeSession::over_prepared(&cplan, &ops, &backend, &mut kv)?;
            let none = HeadInterventionPlan::none();
            for &tok in tokens {
                let o = sess.step_intervened(tok, &mut seen, iv, &none)?;
                fired += o.firings.len();
                let l = o.logits.ok_or("no logits")?;
                hashes.push(hash_f32(&[&l]));
                logits = l;
            }
        }
        let mut layers_kv = Vec::new();
        for layer in 0..depth {
            kv.prepare_layer(layer);
            layers_kv.push(kv.rows(layer).to_owned_rows());
        }
        Ok(Pass { seen, fired, hashes, logits, kv: layers_kv })
    };

    let mut report = Vec::new();
    let mut all_ok = true;
    for code in &args[3..] {
        let target = plan_json["targets"].as_array().ok_or("targets")?.iter()
            .find(|t| t["code"] == code.as_str()).ok_or("code not in plan")?;
        let row = rows.get(code).ok_or("code not in runner output")?;
        let prompt = toks(&target["token_ids"]);
        let path = toks(&target["path"]);
        let n = prompt.len();
        let mut forced = prompt.clone();
        forced.extend_from_slice(&path[..path.len() - 1]);
        let mut diffs: Vec<String> = Vec::new();
        let nat = pass(&forced, &InterventionPlan::none())?;
        let nat_hashes: Vec<String> = row["natural"]["step_logit_sha256"].as_array()
            .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default();
        if nat_hashes != nat.hashes {
            diffs.push("natural step logit hashes".into());
        }
        let subject = target["subject_arms"].as_bool().ok_or("subject_arms flag")?;
        let roles: &[&str] = if subject { &["B", "B2", "C", "C2", "B_s", "B2_s", "C_s"] } else { &["B", "B2", "C", "C2"] };
        let expected: Vec<(String, Vec<(usize, String)>, bool)> = protocol_arms(n).into_iter()
            .filter(|(name, _, _)| subject || !(name.starts_with("W-subject") || name.starts_with("W-sclamp")
                                                || name.starts_with("W-comb")))
            .collect();
        let recorded: std::collections::BTreeSet<String> = row["arms"].as_object()
            .map(|m| m.keys().cloned().collect()).unwrap_or_default();
        let wanted: std::collections::BTreeSet<String> = expected.iter().map(|a| a.0.clone()).collect();
        if recorded != wanted {
            diffs.push(format!("arm set differs from the declared shape: {:?}", recorded.symmetric_difference(&wanted).collect::<Vec<_>>()));
        }
        let donor_keys: std::collections::BTreeSet<String> = row["donors"].as_object()
            .map(|m| m.keys().cloned().collect()).unwrap_or_default();
        if donor_keys != roles.iter().map(|r| r.to_string()).collect() {
            diffs.push("donor set differs from the declared shape".into());
        }
        let mut sources: BTreeMap<String, Pass> = BTreeMap::new();
        for &role in roles {
            let mut tokens = toks(&target["donors"][role]["token_ids"]);
            tokens.extend_from_slice(&[5628, 528]);
            let p = pass(&tokens, &InterventionPlan::none())?;
            for ((l, pos), v) in &p.seen.0 {
                if *pos >= 4 && *pos <= n + 1 {
                    let key = format!("{l}|{pos}");
                    if row["donors"][role]["carriers"][&key].as_str() != Some(vector_sha256(v).as_str()) {
                        diffs.push(format!("donor {role} carrier {key}"));
                    }
                }
            }
            sources.insert(role.to_string(), p);
        }
        for (name, replace, single) in expected.clone() {
            let rec = &row["arms"][&name];
            if rec.is_null() {
                diffs.push(format!("{name}: missing from runner output"));
                continue;
            }
            let mut iv = InterventionPlan::none();
            let mut count = 0;
            for (position, src) in &replace {
                let source = if src == "natural" { &nat } else { &sources[src] };
                let layers: Vec<usize> = if single { vec![26] } else { (0..depth).collect() };
                for layer in layers {
                    let v = source.seen.0.get(&(layer, *position)).ok_or("source carrier")?.clone();
                    let h = vector_sha256(&v);
                    if rec["carriers"][format!("{layer}|{position}")].as_str() != Some(h.as_str()) {
                        diffs.push(format!("{name}: carrier {layer}|{position}"));
                    }
                    let prov = VectorProvenance::Captured { run_id: name.clone(), layer,
                        site: SublayerSite::Ffn, position: *position, sha256: h };
                    iv = iv.with(Intervention::replace(Address::new(layer, SublayerSite::Ffn, [*position])?, v, prov)?)?;
                    count += 1;
                }
            }
            let p = pass(&forced, &iv)?;
            if p.fired != count || rec["firings"].as_u64() != Some(count as u64) {
                diffs.push(format!("{name}: firings {} / runner {} / declared {count}", p.fired, rec["firings"]));
            }
            for (position, _) in &replace {
                for layer in 0..depth {
                    let h = hash_f32(&[&p.kv[layer].0[*position], &p.kv[layer].1[*position]]);
                    if rec["kv_sha256"][format!("{layer}|{position}")].as_str() != Some(h.as_str()) {
                        diffs.push(format!("{name}: kv {layer}|{position}"));
                    }
                }
            }
            let r = &rec["readout"];
            let next = p.logits.iter().enumerate()
                .fold(0usize, |b, (i, v)| if *v > p.logits[b] { i } else { b });
            if r["next"].as_u64() != Some(next as u64) {
                diffs.push(format!("{name}: next token"));
            }
            if r["next_logit_sha256"].as_str() != p.hashes.last().map(String::as_str) {
                diffs.push(format!("{name}: next logit hash"));
            }
            let cand_ok = r["candidate_logits"].as_array().map(|a| {
                a.len() == candidates.len() && a.iter().zip(&candidates)
                    .all(|(x, c)| x.as_f64() == Some(p.logits[*c as usize] as f64))
            }).unwrap_or(false);
            if !cand_ok {
                diffs.push(format!("{name}: candidate logits"));
            }
            // Log-normaliser, summed here in ascending order of logit (the
            // runner sums in vocabulary order): agreement to 1e-9.
            let mut sorted: Vec<f64> = p.logits.iter().map(|v| *v as f64).collect();
            sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let m = *sorted.last().unwrap();
            let lse = m + sorted.iter().map(|v| (v - m).exp()).sum::<f64>().ln();
            if r["log_normalizer"].as_f64().map(|x| (x - lse).abs() > 1e-9).unwrap_or(true) {
                diffs.push(format!("{name}: log-normaliser"));
            }
        }
        all_ok &= diffs.is_empty();
        report.push(json!({"code": code, "subject_arms": subject, "arms_checked": expected.len(),
                           "agree": diffs.is_empty(), "differences": diffs}));
        eprintln!("checked {code}");
    }
    std::fs::write(&args[2], serde_json::to_vec_pretty(&json!({
        "schema": "larql.gwbreadcrumb2.spotcheck.v1", "all_agree": all_ok, "targets": report}))?)?;
    if !all_ok {
        return Err("spot check found differences".into());
    }
    Ok(())
}
