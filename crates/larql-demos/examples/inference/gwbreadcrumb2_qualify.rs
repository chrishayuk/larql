//! GW-BREADCRUMB-2 qualification: what a whole-position carrier
//! replacement does to a position's keys and values.
//!
//! Qualification only. It decides nothing about the answer and runs no
//! causal comparison. For a foreign donor it records key/value and carrier
//! comparisons only: no next token, no logits and no continuation are read
//! or written, by construction.
//!
//! It uses the existing FFN-site carrier replacement and reads the
//! caller-owned key/value state after each run. It adds no editing
//! capability and shares no code with the GW-BREADCRUMB-1 runner or spot
//! check.
//!
//! Checks, per (target, donor) pair from a sealed GW-BREADCRUMB-1 protocol:
//!   Q4  the plan declares no layer scale on any layer, and every layer
//!       writes one unscaled FFN carrier per position;
//!   Q0  the natural run is reproducible (two runs bit-identical);
//!   Q1  whole-position self-transplant at ` in`: logit hash at every step
//!       and every key/value row equal to the natural run;
//!   Q2  the same at the subject positions;
//!   Q3  whole-position foreign transplant at ` in`: keys/values at ` in`
//!       equal the donor's own at layers 1..L-1 and the target's at layer
//!       0; rows of earlier positions untouched; every firing landed;
//!   Q3s the same at the subject positions (W-subject: layers 1..L-1);
//!   Q5  the layer-0 key/value difference between target and donor at the
//!       subject positions, the residue W-subject leaves;
//!   Qc1 Q1 and Q2 together in one run (self-transplant, combined arm);
//!   Qc3 Q3 and Q3s together in one run (foreign, combined arm);
//!   Qcl1 W-subject-clamped with the target as subject source (identity);
//!   Qcl3 W-subject-clamped with the donor as subject source: subject
//!       layers 1..L-1 the donor's, P0..P2 the target's at every layer,
//!       earlier positions untouched, path layers recorded.
//! Q3, Q3s and Qc3 also list, per unreplaced position after the first
//! replaced one, the layers whose rows are unchanged (observational).
//!
//! Usage: gwbreadcrumb2_qualify SEALED_PROTOCOL OUT.jsonl CODE [CODE ...]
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
    kv::{KvState, RowKvState},
    operands::OperandStore,
    prepared::{ExecutionSlice, PreparedOperands},
    production::ProductionBackend,
};
use larql_vindex::format::vindex3::opplan::{plan_component_ops, ComponentOpPlan};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

/// Every FFN carrier write, keyed by (layer, position): the last value
/// written, how many writes, and whether any carried a layer scale.
#[derive(Default)]
struct Writes {
    ffn: BTreeMap<(usize, usize), (Vec<f32>, usize)>,
    scaled: usize,
}

impl StepObserver for Writes {
    fn event(&mut self, _: StepEvent) {}
    fn carrier_write(&mut self, record: CarrierWriteRecord<'_>) {
        if record.site == SublayerSite::Ffn {
            let entry = self
                .ffn
                .entry((record.layer, record.position))
                .or_insert_with(|| (Vec::new(), 0));
            entry.0 = record.after.to_vec();
            entry.1 += 1;
        }
        if record.layer_scale.is_some() {
            self.scaled += 1;
        }
    }
}

/// Keys and values per layer, per absolute position, as the cache held
/// them after the run.
type Rows = Vec<(Vec<Vec<f32>>, Vec<Vec<f32>>)>;

struct Run {
    writes: Writes,
    firings: usize,
    /// One hash per step. Only ever compared for self-transplants; never
    /// written out.
    logit_hashes: Vec<String>,
    rows: Rows,
}

struct Model {
    plan: ComponentOpPlan,
    ops: PreparedOperands,
    backend: ProductionBackend,
}

fn logits_sha(logits: &[f32]) -> String {
    let mut digest = Sha256::new();
    for v in logits {
        digest.update(v.to_bits().to_le_bytes());
    }
    format!("sha256:{:x}", digest.finalize())
}

fn feed(model: &Model, tokens: &[u32], interventions: &InterventionPlan) -> Result<Run> {
    let mut writes = Writes::default();
    let mut kv = RowKvState::default();
    let mut firings = 0;
    let mut logit_hashes = Vec::new();
    {
        let mut session =
            DecodeSession::over_prepared(&model.plan, &model.ops, &model.backend, &mut kv)?;
        let none = HeadInterventionPlan::none();
        for &token in tokens {
            let out = session.step_intervened(token, &mut writes, interventions, &none)?;
            firings += out.firings.len();
            let logits = out
                .logits
                .as_deref()
                .ok_or("a step returned no logits; the whole-stack plan should carry the head")?;
            logit_hashes.push(logits_sha(logits));
        }
    }
    let mut rows = Vec::new();
    for layer in 0..model.plan.layers.len() {
        kv.prepare_layer(layer);
        rows.push(kv.rows(layer).to_owned_rows());
    }
    Ok(Run {
        writes,
        firings,
        logit_hashes,
        rows,
    })
}

/// Replace the FFN carrier at every layer of each position in `positions`
/// with `source`'s own carrier at the same layer and position.
fn whole_position(
    model: &Model,
    source: &Run,
    source_id: &str,
    positions: &[usize],
) -> Result<(InterventionPlan, Vec<((usize, usize), String)>)> {
    whole_position_onto(model, InterventionPlan::none(), Vec::new(), source, source_id, positions)
}

/// As [`whole_position`], adding to an existing plan: how a clamp combines
/// a donor's carriers at some positions with the target's own at others.
fn whole_position_onto(
    model: &Model,
    mut plan: InterventionPlan,
    mut injected: Vec<((usize, usize), String)>,
    source: &Run,
    source_id: &str,
    positions: &[usize],
) -> Result<(InterventionPlan, Vec<((usize, usize), String)>)> {
    for &position in positions {
        for layer in 0..model.plan.layers.len() {
            let vector = source
                .writes
                .ffn
                .get(&(layer, position))
                .ok_or("source carrier absent")?
                .0
                .clone();
            let sha = vector_sha256(&vector);
            let provenance = VectorProvenance::Captured {
                run_id: source_id.to_string(),
                layer,
                site: SublayerSite::Ffn,
                position,
                sha256: sha.clone(),
            };
            let address = Address::new(layer, SublayerSite::Ffn, [position])?;
            plan = plan.with(Intervention::replace(address, vector, provenance)?)?;
            injected.push(((layer, position), sha));
        }
    }
    Ok((plan, injected))
}

/// Every injected vector is what the run found at its address, written once.
fn landed(run: &Run, injected: &[((usize, usize), String)]) -> bool {
    run.firings == injected.len()
        && injected.iter().all(|(at, sha)| {
            run.writes
                .ffn
                .get(at)
                .is_some_and(|(v, n)| *n == 1 && vector_sha256(v) == *sha)
        })
}

fn rows_equal(a: &Run, b: &Run, layer: usize, position: usize) -> bool {
    a.rows[layer].0[position] == b.rows[layer].0[position]
        && a.rows[layer].1[position] == b.rows[layer].1[position]
}

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let (mut d, mut n) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        d += f64::from(x - y).powi(2);
        n += f64::from(*x).powi(2);
    }
    (d / n.max(f64::MIN_POSITIVE)).sqrt()
}

const HEAD: [u32; 4] = [2, 818, 2891, 529];
const IS: u32 = 563;
const LOCATED_IN: [u32; 2] = [5628, 528];

/// A country's accepted first tokens, as the sealed targets record them.
fn country_tokens(sealed: &Value) -> Result<BTreeMap<String, Vec<u64>>> {
    let mut out = BTreeMap::new();
    for t in sealed["targets"].as_array().ok_or("targets absent")? {
        let country = t["country"].as_str().ok_or("country absent")?;
        let b_country = t["b_country"].as_str().ok_or("b_country absent")?;
        let own: Vec<u64> = t["target_tokens"].as_array().ok_or("tokens")?
            .iter().filter_map(Value::as_u64).collect();
        let theirs: Vec<u64> = t["donor_tokens"].as_array().ok_or("tokens")?
            .iter().filter_map(Value::as_u64).collect();
        out.insert(country.to_string(), own);
        out.insert(b_country.to_string(), theirs);
    }
    Ok(out)
}

fn country_of(code: &str) -> &str {
    code.split('.').next().unwrap_or(code)
}

/// A second foreign donor for a qualification pair: a sealed region of equal
/// prompt length whose country is neither A's nor B's, token-disjoint from
/// both, first by a fixed hash rank. Qualification only.
fn second_foreign(
    sealed: &Value,
    prompts: &BTreeMap<String, Vec<u32>>,
    a: &str,
    b: &str,
) -> Result<String> {
    let tokens = country_tokens(sealed)?;
    let disjoint = |x: &str, y: &str| match (tokens.get(x), tokens.get(y)) {
        (Some(p), Some(q)) => !p.iter().any(|t| q.contains(t)),
        _ => false,
    };
    let n = prompts[a].len();
    let mut ranked: Vec<(String, String)> = prompts
        .iter()
        .filter(|(code, p)| p.len() == n && code.as_str() != a && code.as_str() != b)
        .filter(|(code, _)| {
            let c = country_of(code);
            c != country_of(a) && c != country_of(b) && disjoint(c, country_of(a))
                && disjoint(c, country_of(b))
        })
        .map(|(code, _)| {
            let key = format!("{:x}", Sha256::digest(
                serde_json::to_vec(&json!(["larql-gwbreadcrumb2-qualify-b2-v1", a, code]))
                    .unwrap_or_default()));
            (key, code.clone())
        })
        .collect();
    ranked.sort();
    ranked.into_iter().next().map(|(_, c)| c).ok_or_else(|| format!("{a}: no B2").into())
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
        return Err("Usage: gwbreadcrumb2_qualify SEALED OUT CODE [CODE ...]".into());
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
    let layers = model.plan.layers.len();
    let mut out = File::options().write(true).create_new(true).open(&args[1])?;

    // Q4, from the plan alone.
    let scaled_layers: Vec<usize> = (0..layers)
        .filter(|&l| model.plan.layers[l].layer_scale.is_some())
        .collect();
    writeln!(
        out,
        "{}",
        json!({"check": "Q4-plan", "layers": layers, "layers_with_layer_scale": scaled_layers,
               "pass": scaled_layers.is_empty()})
    )?;

    let mut prompts = BTreeMap::new();
    for region in sealed["regions"].as_array().ok_or("regions absent")? {
        prompts.insert(
            region["code"].as_str().ok_or("code absent")?.to_string(),
            ids(&region["token_ids"])?,
        );
    }
    // The template's shared head and its one-token tail (` is`) across every
    // sealed prompt; the subject is what lies between.
    let all: Vec<&Vec<u32>> = prompts.values().collect();
    let head = (0..all[0].len())
        .take_while(|&i| all.iter().all(|p| p.len() > i && p[i] == all[0][i]))
        .count();
    if !all.iter().all(|p| p.last() == all[0].last()) {
        return Err("sealed prompts do not share a final token".into());
    }

    for code in &args[2..] {
        let target = sealed["targets"]
            .as_array()
            .ok_or("targets absent")?
            .iter()
            .find(|t| t["code"] == code.as_str())
            .ok_or_else(|| format!("{code} is not a sealed target"))?;
        let donor_code = target["b"].as_str().ok_or("donor absent")?;
        let (prompt, donor_prompt) = (&prompts[code], &prompts[donor_code]);
        let n = prompt.len();
        if donor_prompt.len() != n {
            return Err(format!("{code}: donor prompt length differs").into());
        }
        let path = ids(&target["path"])?;
        // The target's teacher-forced sequence up to the answer position.
        let mut forced = prompt.clone();
        forced.extend_from_slice(&path[..path.len() - 1]);
        // The donor's sequence up to and including ` in`, with the same
        // tokens after the prompt.
        let mut donor_tokens = donor_prompt.clone();
        donor_tokens.extend_from_slice(&path[..2]);
        let p_in = n + 1;
        let subject: Vec<usize> = (head..n - 1).collect();

        let natural = feed(&model, &forced, &InterventionPlan::none())?;
        let again = feed(&model, &forced, &InterventionPlan::none())?;
        let donor = feed(&model, &donor_tokens, &InterventionPlan::none())?;

        // Q4 on the run: one unscaled FFN write per layer and position.
        let per_site_once = (0..layers)
            .all(|l| (0..forced.len()).all(|p| natural.writes.ffn.get(&(l, p)).is_some_and(|w| w.1 == 1)));
        writeln!(
            out,
            "{}",
            json!({"check": "Q4-run", "code": code, "one_write_per_layer_position": per_site_once,
                   "scaled_writes": natural.writes.scaled,
                   "pass": per_site_once && natural.writes.scaled == 0})
        )?;

        // Q0.
        let reproducible = natural.logit_hashes == again.logit_hashes && natural.rows == again.rows;
        writeln!(out, "{}", json!({"check": "Q0", "code": code, "pass": reproducible}))?;

        // Q1, Q2 and Qc1: self-transplants against the natural run.
        let combined: Vec<usize> = subject.iter().copied().chain([p_in]).collect();
        for (check, positions) in [
            ("Q1-self-in", vec![p_in]),
            ("Q2-self-subject", subject.clone()),
            ("Qc1-self-combined", combined.clone()),
        ] {
            let (plan, injected) = whole_position(&model, &natural, code, &positions)?;
            let run = feed(&model, &forced, &plan)?;
            let logits_equal = run.logit_hashes == natural.logit_hashes;
            let rows_all_equal = run.rows == natural.rows;
            let ok = landed(&run, &injected);
            writeln!(
                out,
                "{}",
                json!({"check": check, "code": code, "positions": positions,
                       "replacements": injected.len(), "landed": ok,
                       "every_step_logit_hash_equal": logits_equal,
                       "every_kv_row_equal": rows_all_equal,
                       "pass": ok && logits_equal && rows_all_equal})
            )?;
        }

        // Q3 and Q3s: foreign whole-position transplants. Only key/value and
        // carrier facts are computed below; the run's logits are dropped.
        let donor_for_subject = feed(&model, donor_prompt, &InterventionPlan::none())?;
        // Qc3 takes both sets from the donor's run through ` in`; its subject
        // positions are causally before ` located in`, so they equal the
        // prompt-only run's.
        for (check, source, positions) in [
            ("Q3-foreign-in", &donor, vec![p_in]),
            ("Q3s-foreign-subject", &donor_for_subject, subject.clone()),
            ("Qc3-foreign-combined", &donor, combined.clone()),
        ] {
            let (plan, injected) = whole_position(&model, source, donor_code, &positions)?;
            let mut run = feed(&model, &forced, &plan)?;
            run.logit_hashes.clear();
            let ok = landed(&run, &injected);
            let first = *positions.iter().min().ok_or("no positions")?;
            let mut per_position = Vec::new();
            let mut pass = ok;
            for &p in &positions {
                // Every layer, classified: equal to the donor's own row,
                // to the target's natural row, to both (possible where the
                // inputs coincide), or to neither.
                let (mut donor_only, mut target_only, mut both, mut neither) =
                    (Vec::new(), Vec::new(), Vec::new(), Vec::new());
                for l in 0..layers {
                    match (rows_equal(&run, source, l, p), rows_equal(&run, &natural, l, p)) {
                        (true, true) => both.push(l),
                        (true, false) => donor_only.push(l),
                        (false, true) => target_only.push(l),
                        (false, false) => neither.push(l),
                    }
                }
                let layer0_target = rows_equal(&run, &natural, 0, p);
                let upper_donor = (1..layers).all(|l| rows_equal(&run, source, l, p));
                pass &= layer0_target && upper_donor && neither.is_empty();
                per_position.push(json!({"position": p, "token_same_in_donor": forced[p] == donor_tokens.get(p).copied().unwrap_or(u32::MAX),
                                         "layers_equal_donor_only": donor_only,
                                         "layers_equal_target_only": target_only,
                                         "layers_equal_both": both,
                                         "layers_equal_neither": neither}));
            }
            // Positions before the first replaced one cannot see it and must
            // be untouched. Positions after it attend to it and are expected
            // to change; they are counted, not checked.
            let earlier_mismatches: Vec<(usize, usize)> = (0..layers)
                .flat_map(|l| (0..first).map(move |p| (l, p)))
                .filter(|&(l, p)| !rows_equal(&run, &natural, l, p))
                .collect();
            pass &= earlier_mismatches.is_empty();
            let last = *positions.iter().max().ok_or("no positions")?;
            let downstream_changed = (0..layers)
                .flat_map(|l| (last + 1..forced.len()).map(move |p| (l, p)))
                .filter(|&(l, p)| !rows_equal(&run, &natural, l, p))
                .count();
            // Observational: per position after the first replaced one and
            // not itself replaced, the layers whose rows are unchanged. Not
            // a pass condition.
            let unchanged_layers: Vec<Value> = (first..forced.len())
                .filter(|p| !positions.contains(p))
                .map(|p| {
                    let kind = if p > last { "after_all_replaced" } else { "between_replaced" };
                    let same: Vec<usize> =
                        (0..layers).filter(|&l| rows_equal(&run, &natural, l, p)).collect();
                    json!({"position": p, "kind": kind, "unchanged_layers": same})
                })
                .collect();
            writeln!(
                out,
                "{}",
                json!({"check": check, "code": code, "donor": donor_code,
                       "replacements": injected.len(), "landed": ok,
                       "earlier_positions": first,
                       "earlier_layer_position_mismatches": earlier_mismatches,
                       "downstream_positions": forced.len() - last - 1,
                       "downstream_rows_changed_not_checked": downstream_changed,
                       "unchanged_layers_by_position": unchanged_layers,
                       "positions": per_position, "pass": pass})
            )?;
        }

        // Qcl: W-subject-clamped. The subject from a source at every layer;
        // P0, P1 and P2 pinned at every layer to the target's own natural
        // carriers. Qcl1 uses the target itself as the subject source
        // (identity); Qcl3 the donor. Only key/value and carrier facts are
        // kept for Qcl3.
        let clamped: Vec<usize> = vec![n - 1, n, p_in];
        for (check, source, source_id) in [
            ("Qcl1-self-clamped", &natural, code.as_str()),
            ("Qcl3-foreign-clamped", &donor_for_subject, donor_code),
        ] {
            let (plan, injected) = whole_position(&model, source, source_id, &subject)?;
            let (plan, injected) =
                whole_position_onto(&model, plan, injected, &natural, code, &clamped)?;
            let mut run = feed(&model, &forced, &plan)?;
            let ok = landed(&run, &injected);
            let mut pass = ok;
            let mut record = json!({"check": check, "code": code, "donor": source_id,
                                    "subject_positions": subject, "clamped_positions": clamped,
                                    "replacements": injected.len(), "landed": ok});
            if check == "Qcl1-self-clamped" {
                let logits_equal = run.logit_hashes == natural.logit_hashes;
                let rows_all_equal = run.rows == natural.rows;
                pass &= logits_equal && rows_all_equal;
                record["every_step_logit_hash_equal"] = json!(logits_equal);
                record["every_kv_row_equal"] = json!(rows_all_equal);
            } else {
                run.logit_hashes.clear();
                let mut subject_rows = Vec::new();
                for &p in &subject {
                    let layer0_target = rows_equal(&run, &natural, 0, p);
                    let donor_layers: Vec<usize> =
                        (0..layers).filter(|&l| rows_equal(&run, source, l, p)).collect();
                    let upper_donor = (1..layers).all(|l| rows_equal(&run, source, l, p));
                    pass &= layer0_target && upper_donor;
                    subject_rows.push(json!({"position": p, "layer0_equals_target": layer0_target,
                                             "layers_equal_donor": donor_layers}));
                }
                // The clamp's own claim: P0, P1 and P2 are the target's
                // natural rows at every layer.
                let mut clamp_rows = Vec::new();
                for &p in &clamped {
                    let off: Vec<usize> =
                        (0..layers).filter(|&l| !rows_equal(&run, &natural, l, p)).collect();
                    pass &= off.is_empty();
                    clamp_rows.push(json!({"position": p, "layers_not_equal_target": off}));
                }
                let earlier_mismatches: Vec<(usize, usize)> = (0..layers)
                    .flat_map(|l| (0..subject[0]).map(move |p| (l, p)))
                    .filter(|&(l, p)| !rows_equal(&run, &natural, l, p))
                    .collect();
                pass &= earlier_mismatches.is_empty();
                let path: Vec<Value> = (p_in + 1..forced.len())
                    .map(|p| {
                        let same: Vec<usize> =
                            (0..layers).filter(|&l| rows_equal(&run, &natural, l, p)).collect();
                        json!({"position": p, "unchanged_layers": same})
                    })
                    .collect();
                record["subject"] = json!(subject_rows);
                record["clamped"] = json!(clamp_rows);
                record["earlier_layer_position_mismatches"] = json!(earlier_mismatches);
                record["path_unchanged_layers_observational"] = json!(path);
            }
            record["pass"] = json!(pass);
            writeln!(out, "{record}")?;
        }

        // Q6: stage-0 previews. The literal template coordinates; W-in from
        // the same-country donor C and from a second foreign donor B2; the
        // layer-26 single-layer arm's provenance; readout determinism under
        // foreign plans. No foreign-donor logit or token is written.
        let head_literal = prompt[..4] == HEAD && donor_prompt[..4] == HEAD;
        let p0_is = prompt[n - 1] == IS && donor_prompt[n - 1] == IS;
        let located_in = path[..2] == LOCATED_IN;
        writeln!(
            out,
            "{}",
            json!({"check": "Q6-coordinates", "code": code, "head_literal": head_literal,
                   "p0_is": p0_is, "path_begins_located_in": located_in,
                   "pass": head_literal && p0_is && located_in})
        )?;
        let c_code = target["c"].as_str().ok_or("c absent")?;
        let b2_code = second_foreign(&sealed, &prompts, code, donor_code)?;
        for (check, other) in [("Q6-foreign-in-C", c_code), ("Q6-foreign-in-B2", b2_code.as_str())] {
            let mut tokens = prompts[other].clone();
            if tokens.len() != n {
                return Err(format!("{code}: {other} prompt length differs").into());
            }
            tokens.extend_from_slice(&path[..2]);
            let source = feed(&model, &tokens, &InterventionPlan::none())?;
            let (plan, injected) = whole_position(&model, &source, other, &[p_in])?;
            let first_run = feed(&model, &forced, &plan)?;
            let second_run = feed(&model, &forced, &plan)?;
            // Compared in memory, never written.
            let deterministic = first_run.logit_hashes == second_run.logit_hashes
                && first_run.rows == second_run.rows;
            let run = first_run;
            let ok = landed(&run, &injected);
            let donor_layers: Vec<usize> =
                (0..layers).filter(|&l| rows_equal(&run, &source, l, p_in)).collect();
            let target_layers: Vec<usize> =
                (0..layers).filter(|&l| rows_equal(&run, &natural, l, p_in)).collect();
            let earlier = (0..layers).all(|l| (0..p_in).all(|p| rows_equal(&run, &natural, l, p)));
            let provenance = (1..layers).all(|l| donor_layers.contains(&l))
                && target_layers.contains(&0);
            writeln!(
                out,
                "{}",
                json!({"check": check, "code": code, "donor": other, "landed": ok,
                       "readout_deterministic": deterministic,
                       "p2_layers_equal_donor": donor_layers,
                       "p2_layers_equal_target": target_layers,
                       "earlier_positions_untouched": earlier,
                       "pass": ok && deterministic && provenance && earlier})
            )?;
        }
        {
            let layer = 26;
            let vector = donor.writes.ffn.get(&(layer, p_in)).ok_or("carrier absent")?.0.clone();
            let sha = vector_sha256(&vector);
            let provenance = VectorProvenance::Captured {
                run_id: donor_code.to_string(), layer, site: SublayerSite::Ffn,
                position: p_in, sha256: sha.clone(),
            };
            let plan = InterventionPlan::none().with(Intervention::replace(
                Address::new(layer, SublayerSite::Ffn, [p_in])?, vector, provenance)?)?;
            let mut run = feed(&model, &forced, &plan)?;
            run.logit_hashes.clear();
            let ok = landed(&run, &[((layer, p_in), sha)]);
            let target_layers: Vec<usize> =
                (0..layers).filter(|&l| rows_equal(&run, &natural, l, p_in)).collect();
            let donor_layers: Vec<usize> =
                (0..layers).filter(|&l| rows_equal(&run, &donor, l, p_in)).collect();
            let expected_target = (0..=layer).all(|l| target_layers.contains(&l));
            let expected_donor = donor_layers.contains(&(layer + 1));
            writeln!(
                out,
                "{}",
                json!({"check": "Q6-L26-provenance", "code": code, "landed": ok,
                       "p2_layers_equal_target": target_layers,
                       "p2_layers_equal_donor": donor_layers,
                       "pass": ok && expected_target && expected_donor})
            )?;
        }

        // Q5: the residue W-subject leaves — layer-0 rows at the subject
        // positions, target against donor, beside the same distance at
        // layer 1 for scale. Both from natural runs.
        let mut residue = Vec::new();
        for &p in &subject {
            let k0 = rel_l2(&natural.rows[0].0[p], &donor_for_subject.rows[0].0[p]);
            let v0 = rel_l2(&natural.rows[0].1[p], &donor_for_subject.rows[0].1[p]);
            let k1 = rel_l2(&natural.rows[1].0[p], &donor_for_subject.rows[1].0[p]);
            let v1 = rel_l2(&natural.rows[1].1[p], &donor_for_subject.rows[1].1[p]);
            residue.push(json!({"position": p, "same_token": prompt[p] == donor_prompt[p],
                                "layer0_key_rel_l2": k0, "layer0_value_rel_l2": v0,
                                "layer1_key_rel_l2": k1, "layer1_value_rel_l2": v1}));
        }
        writeln!(
            out,
            "{}",
            json!({"check": "Q5-residue", "code": code, "donor": donor_code,
                   "subject_positions": subject, "residue": residue})
        )?;
        eprintln!("qualified {code}");
    }

    // Q7: a same-country pair sharing a subject token at the same position,
    // from the sealed regions. W-subject on the prompt alone; per subject
    // position, which layers equal the donor's, the target's, or both.
    let mut found = None;
    'search: for (a, pa) in &prompts {
        for (b, pb) in &prompts {
            if a < b && pa.len() == pb.len() && country_of(a) == country_of(b) {
                if (4..pa.len() - 1).any(|p| pa[p] == pb[p]) {
                    found = Some((a.clone(), b.clone()));
                    break 'search;
                }
            }
        }
    }
    match found {
        None => writeln!(out, "{}", json!({"check": "Q7-shared-subject-token", "found": false}))?,
        Some((a, b)) => {
            let (pa, pb) = (&prompts[&a], &prompts[&b]);
            let subject: Vec<usize> = (4..pa.len() - 1).collect();
            let natural = feed(&model, pa, &InterventionPlan::none())?;
            let source = feed(&model, pb, &InterventionPlan::none())?;
            let (plan, injected) = whole_position(&model, &source, &b, &subject)?;
            let mut run = feed(&model, pa, &plan)?;
            run.logit_hashes.clear();
            let ok = landed(&run, &injected);
            let mut rows = Vec::new();
            for &p in &subject {
                let (mut donor_only, mut target_only, mut both, mut neither) =
                    (Vec::new(), Vec::new(), Vec::new(), Vec::new());
                for l in 0..layers {
                    match (rows_equal(&run, &source, l, p), rows_equal(&run, &natural, l, p)) {
                        (true, true) => both.push(l),
                        (true, false) => donor_only.push(l),
                        (false, true) => target_only.push(l),
                        (false, false) => neither.push(l),
                    }
                }
                rows.push(json!({"position": p, "token_shared": pa[p] == pb[p],
                                 "prefix_identical": pa[..=p] == pb[..=p],
                                 "layers_equal_donor_only": donor_only,
                                 "layers_equal_target_only": target_only,
                                 "layers_equal_both": both, "layers_equal_neither": neither}));
            }
            writeln!(
                out,
                "{}",
                json!({"check": "Q7-shared-subject-token", "found": true, "target": a,
                       "donor": b, "landed": ok, "positions": rows})
            )?;
        }
    }
    Ok(())
}
