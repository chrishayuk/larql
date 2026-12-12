//! REUSE-001 (experiment, not product): an activation-patching sweep, every layer x every position, computed two ways.
//!
//! A patch replaces the residual entering layer l at position t with another prompt's. It can only reach layers >= l and
//! positions >= t, so a base run's carrier (rows >= t entering l) and K/V (rows < t of layers >= l) are exact inputs.
//!   reference  every row through layers l.., no K/V state at all (the backend's batched attention)
//!   reuse      rows t.. through layers l.., over the base run's K/V truncated to t
//! Compared as bits of the final logits. `full` is one whole forward pass, what a patch costs without reuse.
//! Usage: patch_sweep <container> <prompts.json> <length> <check_every>
use std::{collections::BTreeMap, path::Path, time::Instant};

use larql_vindex::error::VindexError;
use larql_vindex::format::vindex3::inspect::inspect_container;
use larql_vindex::format::vindex3::opplan::exec::kv::{KvState, RowKvState};
use larql_vindex::format::vindex3::opplan::exec::operands::OperandStore;
use larql_vindex::format::vindex3::opplan::exec::prepared::{ExecutionSlice, PreparedOperands};
use larql_vindex::format::vindex3::opplan::exec::production::ProductionBackend;
use larql_vindex::format::vindex3::opplan::exec::{
    execute_prepared_streaming, prefill_prepared, prefill_prepared_observed, prefill_resumed, Plane, PlaneEvent, ResumePoint,
};
use larql_vindex::format::vindex3::opplan::plan_component_ops;

fn bits(v: &[f32]) -> Vec<u32> { v.iter().map(|v| v.to_bits()).collect() }
fn med(v: &mut [f64]) -> f64 { v.sort_by(f64::total_cmp); v[v.len() / 2] }

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let dir = Path::new(&a[0]);
    let prompts: BTreeMap<String, Vec<u32>> = serde_json::from_slice(&std::fs::read(&a[1])?)?;
    let (length, every): (usize, usize) = (a[2].parse()?, a[3].parse()?);
    let inspection = inspect_container(dir, false)?;
    let plan = plan_component_ops(&inspection, dir, "target")?.plan.ok_or("open plan")?;
    let store = OperandStore::open(dir, &inspection)?;
    let backend = ProductionBackend::new();
    let ops = PreparedOperands::load(&plan, &store, &backend, ExecutionSlice::Full)?;
    let layers = plan.layers.len();
    let names: Vec<&String> = prompts.keys().collect();
    for k in 0..names.len() {
        let (name, donor_name) = (names[k], names[(k + 1) % names.len()]);
        let (ids, donor_ids) = (&prompts[name][..length], &prompts[donor_name][..length]);
        // The planes entering each layer >= 1, and the K/V, of one observed run of each prompt.
        let observe = |ids: &[u32]| -> Result<(Vec<Vec<Vec<f32>>>, RowKvState, Vec<f32>), VindexError> {
            let (mut planes, mut kv) = (vec![], RowKvState::default());
            let out = prefill_prepared_observed(&plan, &ops, ids, &backend, &mut kv, &mut |e| {
                match e {
                    PlaneEvent::Embedded(p) => planes.push(p.try_rows().unwrap().to_vec()),
                    PlaneEvent::Layer { trace, .. } => planes.push(trace.post_layer.try_rows().unwrap().to_vec()),
                    _ => {}
                }
                Ok(())
            })?;
            Ok((planes, kv, out.logits.unwrap()))
        };
        let t0 = Instant::now();
        let (base, base_kv, base_logits) = observe(ids)?;
        let (donor, _, _) = observe(donor_ids)?;
        let observe_ms = t0.elapsed().as_secs_f64() * 1e3;
        let (mut checked, mut same, mut moved, mut sites, mut reuse_ms, mut full_ms) = (0, 0, 0, 0, 0.0, vec![]);
        for layer in 0..layers {
            for at in 0..length {
                let patched = |from: usize| {
                    let mut rows = base[layer][from..].to_vec();
                    rows[at - from] = donor[layer][at].clone();
                    ResumePoint { next_layer: layer, hidden: Plane::Rows(rows) }
                };
                let t = Instant::now();
                let mut kv = base_kv.clone();
                kv.truncate(at).map_err(|e| format!("{e:?}"))?;
                let reuse = prefill_resumed(&plan, &ops, &ids[at..], &backend, &mut kv, patched(at))?.logits.unwrap();
                reuse_ms += t.elapsed().as_secs_f64() * 1e3;
                sites += 1;
                if sites % every == 0 {
                    let reference = execute_prepared_streaming(&plan, &ops, ids, &backend, Some(patched(0)), &mut |_| Ok(()))?.logits.unwrap();
                    checked += 1;
                    same += (bits(&reference) == bits(&reuse)) as usize;
                    moved += (bits(&reference) != bits(&base_logits)) as usize;
                    let t = Instant::now();
                    prefill_prepared(&plan, &ops, ids, &backend, &mut RowKvState::default())?;
                    full_ms.push(t.elapsed().as_secs_f64() * 1e3);
                }
            }
        }
        let full = med(&mut full_ms);
        println!("{}", serde_json::json!({"prompt": name, "donor": donor_name, "layers": layers, "tokens": length, "sites": sites, "checked": checked,
            "identical": same, "patch_changed_the_logits": moved, "full_pass_ms": full, "reuse_ms_per_site": reuse_ms / sites as f64,
            "observe_ms": observe_ms, "sweep_speedup_including_observation": full * sites as f64 / (reuse_ms + observe_ms)}));
    }
    Ok(())
}
