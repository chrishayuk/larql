//! EXT-FFN-1 Q4 / GRAPH-ADDR-0 G15 qualification tool. Not an experiment.
//!
//! It installs no fact. Every extension item it accepts must carry a zero
//! write vector, so no run can change the model's behaviour beyond signed
//! zeros, and it refuses an operand file that says otherwise.
//!
//! For every cell of a plan (prompt token IDs only; no continuation) it runs
//! the prompt through six paths and compares them bit for bit:
//!
//!   A  fully local, unobserved
//!   B  fully local, observed: FFN input row, FFN output, `down_proj` input
//!      `a(h)` at the declared layers, and the carrier after the FFN write
//!   C  dense-FFN coordinator with an in-process provider, base FFN only,
//!      firing log off
//!   D  as C, firing log on
//!   E  provider with the extension enabled and no item
//!   F  provider with the operand file's items, reading `a(h)` through
//!      `PreparedDenseFfns::apply_observed`
//!
//! It writes one JSON record per cell, the per-call firing log of path F and
//! the captured `a(h)` rows of path B (for an independent recomputation), and
//! a manifest on completion. It never overwrites.
//!
//! Usage: extffn_qual PLAN.json OPERANDS.json OUT_DIR [FIRST LAST]
use std::collections::BTreeSet;
use std::error::Error;
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use larql_inference::vindex3::dense_ffn::{self, FfnTransport};
use larql_inference::vindex3::{CarrierWriteRecord, StepEvent, StepObserver, SublayerSite};
use larql_vindex::format::vindex3::opplan::exec::observe::InputSite;
use larql_router_protocol::vindex3_ffn::{Binding, Response};
use larql_vindex::format::vindex3::inspect::inspect_container;
use larql_vindex::format::vindex3::opplan::exec::{
    decode::DecodeSession,
    kv::RowKvState,
    operands::OperandStore,
    prepared::{ExecutionSlice, PreparedOperands},
    production::ProductionBackend,
};
use larql_vindex::format::vindex3::opplan::{plan_component_ops, ComponentOpPlan};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

const OPERAND_SCHEMA: &str = "extffn.qual.operands.v1";
const RECORD_SCHEMA: &str = "extffn.qual.record.v1";
const COMPONENT: &str = "target";

fn refuse<T>(reason: impl Into<String>) -> Result<T> {
    Err(format!("REFUSED: {}", reason.into()).into())
}

fn bits_sha(values: &[f32]) -> String {
    let mut d = Sha256::new();
    for v in values {
        d.update(v.to_bits().to_le_bytes());
    }
    format!("sha256:{:x}", d.finalize())
}

fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

// ---------------------------------------------------------------- extension

#[derive(Clone, Copy, Debug, PartialEq)]
enum Shape {
    Linear,
    Shifted,
    Hard,
}

#[derive(Clone, Debug)]
struct Item {
    id: String,
    layer: usize,
    shape: Shape,
    rho: f64,
    m: f64,
    k: Vec<f32>,
    v: Vec<f32>,
}

/// `x = kᵀa`, accumulated in f64 in index order.
fn projection(k: &[f32], a: &[f32]) -> f64 {
    k.iter().zip(a).map(|(k, a)| *k as f64 * *a as f64).sum()
}

/// The gate value `g` such that the contribution is `g · v`.
fn gate(shape: Shape, rho: f64, m: f64, x: f64) -> f64 {
    match shape {
        Shape::Linear => m * x,
        Shape::Shifted => {
            if x > rho {
                m / (1.0 - rho) * (x - rho)
            } else {
                0.0
            }
        }
        Shape::Hard => {
            if x > rho {
                m * x
            } else {
                0.0
            }
        }
    }
}

/// What one call did, for one item.
#[derive(Clone, Debug)]
struct Fire {
    item: String,
    x: f64,
    g: f64,
}

/// Add `Σ g_i v_i` to `base`. An item whose gate is exactly zero does not
/// take part. If no item takes part the add is bypassed and `base` is
/// returned untouched, so its bits (including `-0.0`) survive. Otherwise the
/// sum is formed in f64, rounded to f32 once, and added in f32.
fn extend(base: Vec<f32>, items: &[&Item], a: &[f32]) -> (Vec<f32>, Vec<Fire>, bool) {
    let fires: Vec<Fire> = items
        .iter()
        .map(|it| {
            let x = projection(&it.k, a);
            Fire { item: it.id.clone(), x, g: gate(it.shape, it.rho, it.m, x) }
        })
        .collect();
    if fires.iter().all(|f| f.g == 0.0) {
        return (base, fires, false);
    }
    let mut sum = vec![0f64; base.len()];
    for (it, f) in items.iter().zip(&fires) {
        if f.g != 0.0 {
            for (s, v) in sum.iter_mut().zip(&it.v) {
                *s += f.g * *v as f64;
            }
        }
    }
    let out = base.iter().zip(&sum).map(|(b, s)| *b + *s as f32).collect();
    (out, fires, true)
}

fn read_f32(path: &Path, want: usize, sha: &str) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path)?;
    if format!("sha256:{:x}", Sha256::digest(&bytes)) != sha {
        return refuse(format!("{}: hash differs from the operand file's", path.display()));
    }
    if bytes.len() != want * 4 {
        return refuse(format!("{}: wrong length", path.display()));
    }
    Ok(bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

fn load_items(path: &Path, hidden: usize, width: usize, layers: usize) -> Result<Vec<Item>> {
    let j: Value = serde_json::from_slice(&std::fs::read(path)?)?;
    if j["schema"] != OPERAND_SCHEMA {
        return refuse("operand schema");
    }
    let dir = path.parent().unwrap_or(Path::new("."));
    let mut items = Vec::new();
    for it in j["items"].as_array().ok_or("operand file has no items")? {
        let shape = match it["shape"].as_str() {
            Some("L") => Shape::Linear,
            Some("T") => Shape::Shifted,
            Some("TH") => Shape::Hard,
            _ => return refuse("unknown shape"),
        };
        let layer = it["layer"].as_u64().ok_or("item has no layer")? as usize;
        let rho = it["rho"].as_f64().ok_or("item has no rho")?;
        let m = it["m"].as_f64().ok_or("item has no m")?;
        if layer >= layers || !rho.is_finite() || !m.is_finite() || (shape == Shape::Shifted && rho >= 1.0) {
            return refuse("item out of range");
        }
        let k = read_f32(&dir.join(it["k"]["file"].as_str().ok_or("k")?), width, it["k"]["sha256"].as_str().ok_or("k sha")?)?;
        let v = read_f32(&dir.join(it["v"]["file"].as_str().ok_or("v")?), hidden, it["v"]["sha256"].as_str().ok_or("v sha")?)?;
        if k.iter().chain(&v).any(|x| !x.is_finite()) {
            return refuse("non-finite operand");
        }
        // Qualification scope: no item may change behaviour.
        if v.iter().any(|x| *x != 0.0) {
            return refuse("this tool accepts only zero write vectors");
        }
        items.push(Item { id: it["id"].as_str().ok_or("item has no id")?.to_string(), layer, shape, rho, m, k, v });
    }
    if items.iter().map(|i| &i.id).collect::<BTreeSet<_>>().len() != items.len() {
        return refuse("item id repeated");
    }
    Ok(items)
}

// ----------------------------------------------------------------- provider

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Base,
    Empty,
    Items,
}

struct Call {
    layer: usize,
    row: Vec<f32>,
    base: Vec<f32>,
    returned_is_base: bool,
    added: bool,
    numerically_equal: bool,
    sign_flips: usize,
    a: Option<Vec<f32>>,
    fires: Vec<Fire>,
}

struct State {
    mode: Mode,
    log: bool,
    calls: Vec<Call>,
    count: usize,
}

struct Inner {
    plan: ComponentOpPlan,
    backend: ProductionBackend,
    image: PreparedOperands,
    binding: Binding,
    /// Loaded before binding and immutable afterwards.
    items: Vec<Item>,
    state: Mutex<State>,
}

#[derive(Clone)]
struct Provider(Arc<Inner>);

impl Provider {
    fn set(&self, mode: Mode, log: bool) {
        let mut s = self.0.state.lock().unwrap();
        s.mode = mode;
        s.log = log;
        s.calls.clear();
        s.count = 0;
    }
    fn take(&self) -> (Vec<Call>, usize) {
        let mut s = self.0.state.lock().unwrap();
        (std::mem::take(&mut s.calls), s.count)
    }
    fn run(&self, layer: usize, row: &[f32]) -> std::result::Result<Vec<f32>, String> {
        let me = &self.0;
        let ffns = me.image.dense_ffns().ok_or("missing worker image")?;
        let (mode, log) = {
            let s = me.state.lock().unwrap();
            (s.mode, s.log)
        };
        let here: Vec<&Item> = match mode {
            Mode::Items => me.items.iter().filter(|i| i.layer == layer).collect(),
            _ => Vec::new(),
        };
        let mut call = Call {
            layer,
            row: Vec::new(),
            base: Vec::new(),
            returned_is_base: true,
            added: false,
            numerically_equal: true,
            sign_flips: 0,
            a: None,
            fires: Vec::new(),
        };
        let out = if mode == Mode::Base || here.is_empty() {
            // Base, or an extension with nothing at this layer: the add is
            // bypassed and the base row is returned as computed.
            let base = ffns.apply(&me.plan, &me.backend, layer, row).map_err(|e| e.to_string())?;
            if log {
                call.base = base.clone();
            }
            base
        } else {
            let mut a = Vec::new();
            let base = ffns
                .apply_observed(&me.plan, &me.backend, layer, row, &mut |values| a = values.to_vec())
                .map_err(|e| e.to_string())?;
            let keep = base.clone();
            let (out, fires, added) = extend(base, &here, &a);
            call.returned_is_base = same_bits(&out, &keep);
            call.added = added;
            call.numerically_equal = out.iter().zip(&keep).all(|(x, y)| x == y);
            call.sign_flips = out.iter().zip(&keep).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
            call.fires = fires;
            call.base = keep;
            call.a = Some(a);
            out
        };
        let mut s = me.state.lock().unwrap();
        s.count += 1;
        if log {
            call.row = row.to_vec();
            s.calls.push(call);
        }
        Ok(out)
    }
}

impl FfnTransport for Provider {
    fn bindings(&self) -> Vec<Binding> {
        vec![self.0.binding.clone()]
    }
    fn forward(&self, _shard: usize, layer: usize, row: &[f32]) -> std::result::Result<Response, String> {
        Ok(Response { binding: self.0.binding.clone(), layer, row: self.run(layer, row)? })
    }
    fn forward_bound(&self, _shard: usize, layer: usize, row: &[f32], expected: &Binding) -> std::result::Result<Vec<f32>, String> {
        if *expected != self.0.binding {
            return Err("binding changed".into());
        }
        self.run(layer, row)
    }
}

// ----------------------------------------------------------------- capture

#[derive(Default)]
struct Capture {
    a_layers: BTreeSet<usize>,
    ffn_in: Vec<(usize, Vec<f32>)>,
    ffn_out: Vec<(usize, Vec<f32>)>,
    a: Vec<(usize, Vec<f32>)>,
    carrier: Vec<(usize, usize, Vec<f32>)>,
}

impl StepObserver for Capture {
    fn event(&mut self, _: StepEvent) {}
    fn wants_ffn_down_input(&self, layer: usize) -> bool {
        self.a_layers.contains(&layer)
    }
    fn ffn_down_input(&mut self, layer: usize, values: &[f32]) {
        self.a.push((layer, values.to_vec()));
    }
    fn operand_input(&mut self, layer: usize, site: InputSite, values: &[f32]) {
        match site {
            InputSite::Ffn => self.ffn_in.push((layer, values.to_vec())),
            InputSite::FfnOutput => self.ffn_out.push((layer, values.to_vec())),
            InputSite::Attention => {}
        }
    }
    fn carrier_write(&mut self, record: CarrierWriteRecord<'_>) {
        if record.site == SublayerSite::Ffn {
            self.carrier.push((record.layer, record.position, record.after.to_vec()));
        }
    }
}

struct Noop;
impl StepObserver for Noop {
    fn event(&mut self, _: StepEvent) {}
}

fn run_plain(plan: &ComponentOpPlan, ops: &PreparedOperands, backend: &ProductionBackend, tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
    let mut kv = RowKvState::default();
    let mut session = DecodeSession::over_prepared(plan, ops, backend, &mut kv)?;
    let mut out = Vec::new();
    for &t in tokens {
        out.push(session.step(t)?.logits.ok_or("no logits")?);
    }
    Ok(out)
}

fn run_observed(plan: &ComponentOpPlan, ops: &PreparedOperands, backend: &ProductionBackend, tokens: &[u32], obs: &mut dyn StepObserver) -> Result<Vec<Vec<f32>>> {
    let mut kv = RowKvState::default();
    let mut session = DecodeSession::over_prepared(plan, ops, backend, &mut kv)?;
    let mut out = Vec::new();
    for &t in tokens {
        out.push(session.step_observed(t, obs)?.logits.ok_or("no logits")?);
    }
    Ok(out)
}

fn equal_steps(a: &[Vec<f32>], b: &[Vec<f32>]) -> usize {
    a.iter().zip(b).filter(|(x, y)| !same_bits(x, y)).count() + a.len().abs_diff(b.len())
}

fn max_abs(a: &[Vec<f32>], b: &[Vec<f32>]) -> f64 {
    a.iter().zip(b).flat_map(|(x, y)| x.iter().zip(y).map(|(p, q)| (*p as f64 - *q as f64).abs())).fold(0.0, f64::max)
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 3 && args.len() != 5 {
        return Err("Usage: extffn_qual PLAN.json OPERANDS.json OUT_DIR [FIRST LAST]".into());
    }
    let plan_json: Value = serde_json::from_slice(&std::fs::read(&args[0])?)?;
    let out_dir = PathBuf::from(&args[2]);
    if out_dir.exists() {
        return refuse("output directory exists; a run never overwrites");
    }
    let cells = plan_json["cells"].as_array().ok_or("plan has no cells")?;
    let (first, last) = if args.len() == 5 { (args[3].parse()?, args[4].parse::<usize>()?.min(cells.len())) } else { (0, cells.len()) };
    let container = PathBuf::from(plan_json["container"].as_str().ok_or("plan has no container")?);

    let inspection = inspect_container(&container, true)?;
    let cplan = plan_component_ops(&inspection, &container, COMPONENT)?.plan.ok_or("plan absent")?;
    let layers = cplan.layers.len();
    let backend = ProductionBackend::new();
    let store = OperandStore::open(&container, &inspection)?;
    let local = PreparedOperands::load(&cplan, &store, &backend, ExecutionSlice::Full)?;
    let hidden = local.hidden();

    let worker_store = OperandStore::open(&container, &inspection)?;
    let image = PreparedOperands::load(&cplan, &worker_store, &backend, ExecutionSlice::DenseFfns { start: 0, end: layers })?;
    let binding = dense_ffn::binding(&container, &cplan, &image)?;

    // The FFN width is read from one observed row, before any item loads.
    let mut probe = Capture { a_layers: [0].into_iter().collect(), ..Default::default() };
    run_observed(&cplan, &local, &backend, &[2], &mut probe)?;
    let width = probe.a.first().map(|(_, a)| a.len()).ok_or("no down input observed")?;

    let items = load_items(Path::new(&args[1]), hidden, width, layers)?;
    let item_layers: BTreeSet<usize> = items.iter().map(|i| i.layer).collect();
    let provider = Provider(Arc::new(Inner {
        plan: cplan.clone(),
        backend: ProductionBackend::new(),
        image,
        binding,
        items,
        state: Mutex::new(State { mode: Mode::Base, log: false, calls: Vec::new(), count: 0 }),
    }));
    let coord_store = OperandStore::open(&container, &inspection)?;
    let remote = dense_ffn::prepare_coordinator(&container, &cplan, (&coord_store).into(), &backend, provider.clone())?;

    std::fs::create_dir_all(&out_dir)?;
    let mut records = File::options().write(true).create_new(true).open(out_dir.join("records.jsonl.partial"))?;
    let mut firing = File::options().write(true).create_new(true).open(out_dir.join("firing.jsonl"))?;
    let mut a_rows = File::options().write(true).create_new(true).open(out_dir.join("a_rows.f32"))?;
    let mut a_index = File::options().write(true).create_new(true).open(out_dir.join("a_rows.index.jsonl"))?;
    let mut a_count = 0usize;

    for cell in &cells[first..last] {
        let id = cell["id"].as_str().ok_or("cell has no id")?;
        let tokens: Vec<u32> = cell["token_ids"].as_array().ok_or("no token_ids")?.iter().map(|t| t.as_u64().unwrap_or(u64::MAX) as u32).collect();
        let n = tokens.len();

        // A and B: fully local.
        let a_logits = run_plain(&cplan, &local, &backend, &tokens)?;
        let noop_logits = run_observed(&cplan, &local, &backend, &tokens, &mut Noop)?;
        let mut cap = Capture { a_layers: item_layers.clone(), ..Default::default() };
        let b_logits = run_observed(&cplan, &local, &backend, &tokens, &mut cap)?;
        if cap.ffn_in.len() != n * layers || cap.ffn_out.len() != n * layers || cap.carrier.len() != n * layers || cap.a.len() != n * item_layers.len() {
            return refuse(format!("{id}: capture count is not positions × layers"));
        }
        for (c, ((l_in, _), (l_out, _))) in cap.ffn_in.iter().zip(&cap.ffn_out).enumerate() {
            let (cl, cp, _) = &cap.carrier[c];
            if *l_in != c % layers || *l_out != c % layers || *cl != c % layers || *cp != c / layers {
                return refuse(format!("{id}: capture order is not position-major, layer-minor"));
            }
        }
        // Capture hashes, for the repeat check across processes.
        let mut d = Sha256::new();
        for (_, r) in cap.ffn_in.iter().chain(&cap.ffn_out).chain(&cap.a) {
            for v in r {
                d.update(v.to_bits().to_le_bytes());
            }
        }
        for (_, _, r) in &cap.carrier {
            for v in r {
                d.update(v.to_bits().to_le_bytes());
            }
        }
        let capture_sha = format!("sha256:{:x}", d.finalize());
        for (i, (layer, a)) in cap.a.iter().enumerate() {
            for v in a {
                a_rows.write_all(&v.to_le_bytes())?;
            }
            writeln!(a_index, "{}", json!({"row": a_count, "cell": id, "position": i / item_layers.len(), "layer": layer}))?;
            a_count += 1;
        }

        // C, D, E, F: through the provider.
        let via = |mode: Mode, log: bool| -> Result<(Vec<Vec<f32>>, Vec<Call>, usize)> {
            provider.set(mode, log);
            let logits = run_plain(&cplan, &remote, &backend, &tokens)?;
            let (calls, count) = provider.take();
            Ok((logits, calls, count))
        };
        let (c_logits, _, c_count) = via(Mode::Base, false)?;
        let (d_logits, d_calls, _) = via(Mode::Base, true)?;
        let (e_logits, e_calls, _) = via(Mode::Empty, true)?;
        let (f_logits, f_calls, _) = via(Mode::Items, true)?;

        // Call-to-position mapping: call c is (position c / L, layer c % L),
        // proved by bit equality of the row each call received with the row
        // the local observer saw there, and of the base output likewise.
        let map = |calls: &[Call]| -> (usize, usize, usize) {
            let mut bad_layer = 0;
            let mut bad_in = 0;
            let mut bad_out = 0;
            for (c, call) in calls.iter().enumerate() {
                if call.layer != c % layers {
                    bad_layer += 1;
                }
                if !same_bits(&call.row, &cap.ffn_in[c].1) {
                    bad_in += 1;
                }
                if !same_bits(&call.base, &cap.ffn_out[c].1) {
                    bad_out += 1;
                }
            }
            (bad_layer + calls.len().abs_diff(n * layers), bad_in, bad_out)
        };
        let (d_layer, d_in, d_out) = map(&d_calls);
        let (e_layer, e_in, e_out) = map(&e_calls);
        let (f_layer, f_in, f_out) = map(&f_calls);

        // F: per-call accounting, and the provider's a(h) against the local
        // observer's.
        let mut f = json!({"calls_with_items": 0, "bypassed": 0, "added": 0, "bypassed_not_base_bits": 0,
            "added_not_numerically_equal": 0, "added_rows_with_sign_flips": 0, "sign_flips": 0, "a_differs_from_local": 0});
        let bump = |f: &mut Value, k: &str, by: usize| f[k] = json!(f[k].as_u64().unwrap() + by as u64);
        let mut a_seen = 0usize;
        for (c, call) in f_calls.iter().enumerate() {
            let Some(a) = &call.a else { continue };
            bump(&mut f, "calls_with_items", 1);
            let local_a = &cap.a[a_seen];
            a_seen += 1;
            if local_a.0 != call.layer || !same_bits(a, &local_a.1) {
                bump(&mut f, "a_differs_from_local", 1);
            }
            if call.added {
                bump(&mut f, "added", 1);
                if !call.numerically_equal {
                    bump(&mut f, "added_not_numerically_equal", 1);
                }
                if call.sign_flips > 0 {
                    bump(&mut f, "added_rows_with_sign_flips", 1);
                    bump(&mut f, "sign_flips", call.sign_flips);
                }
            } else {
                bump(&mut f, "bypassed", 1);
                if !call.returned_is_base {
                    bump(&mut f, "bypassed_not_base_bits", 1);
                }
            }
            for fire in &call.fires {
                writeln!(firing, "{}", json!({"cell": id, "call": c, "position": c / layers, "layer": call.layer,
                    "item": fire.item, "x": fire.x, "g": fire.g, "added": call.added}))?;
            }
        }
        if a_seen != cap.a.len() {
            return refuse(format!("{id}: provider saw a different number of item-layer calls"));
        }

        let record = json!({
            "schema": RECORD_SCHEMA, "id": id, "n": n, "layers": layers,
            "step_logit_sha256": a_logits.iter().map(|l| bits_sha(l)).collect::<Vec<_>>(),
            "capture_sha256": capture_sha,
            "steps_differing_from_local": {
                "observed_noop": equal_steps(&a_logits, &noop_logits),
                "observed_capture": equal_steps(&a_logits, &b_logits),
                "provider_base_log_off": equal_steps(&a_logits, &c_logits),
                "provider_base_log_on": equal_steps(&a_logits, &d_logits),
                "provider_empty_extension": equal_steps(&a_logits, &e_logits),
                "provider_zero_items": equal_steps(&a_logits, &f_logits),
            },
            "max_abs_logit_difference_zero_items": max_abs(&a_logits, &f_logits),
            "provider_calls": {"log_off": c_count, "expected": n * layers},
            "mapping": {
                "base": {"layer_or_count": d_layer, "input_row": d_in, "output_row": d_out},
                "empty": {"layer_or_count": e_layer, "input_row": e_in, "output_row": e_out},
                "items": {"layer_or_count": f_layer, "input_row": f_in, "output_row": f_out},
            },
            "zero_items": f,
        });
        writeln!(records, "{record}")?;
        eprintln!("ran {id}");
    }
    drop(records);
    std::fs::rename(out_dir.join("records.jsonl.partial"), out_dir.join("records.jsonl"))?;
    let sha = |p: &Path| -> Result<String> { Ok(format!("sha256:{:x}", Sha256::digest(std::fs::read(p)?))) };
    let manifest = json!({
        "schema": "extffn.qual.manifest.v1", "status": "complete",
        "executable_sha256": sha(&std::env::current_exe()?)?,
        "plan_sha256": sha(Path::new(&args[0]))?,
        "operands_sha256": sha(Path::new(&args[1]))?,
        "records_sha256": sha(&out_dir.join("records.jsonl"))?,
        "firing_sha256": sha(&out_dir.join("firing.jsonl"))?,
        "a_rows_sha256": sha(&out_dir.join("a_rows.f32"))?,
        "cells": [first, last], "layers": layers, "hidden": hidden, "width": width,
        "a_rows": a_count, "item_layers": item_layers,
        "env": {
            "LARQL_CPU_MAX_FORMAT": std::env::var("LARQL_CPU_MAX_FORMAT").ok(),
            "LARQL_CPU_ARITHMETIC": std::env::var("LARQL_CPU_ARITHMETIC").ok(),
            "LARQL_KQUANT_EXEC": std::env::var("LARQL_KQUANT_EXEC").ok(),
            "RAYON_NUM_THREADS": std::env::var("RAYON_NUM_THREADS").ok(),
        },
    });
    std::fs::write(out_dir.join("manifest.json"), serde_json::to_vec_pretty(&manifest)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn item(shape: Shape, rho: f64, v: Vec<f32>) -> Item {
        Item { id: "t".into(), layer: 0, shape, rho, m: 2.0, k: vec![1.0, 0.0], v }
    }

    /// N2 unit test: a row holding `-0.0` keeps its bits when nothing fires.
    /// An implementation that adds `+0.0` would turn it into `+0.0`.
    #[test]
    fn bypass_preserves_negative_zero() {
        let base = vec![-0.0f32, 1.5];
        let (out, _, added) = extend(base.clone(), &[], &[1.0, 1.0]);
        assert!(!added && same_bits(&out, &base));
        let gated = item(Shape::Hard, 5.0, vec![0.0, 0.0]);
        let (out, fires, added) = extend(base.clone(), &[&gated], &[1.0, 1.0]);
        assert!(!added && fires[0].g == 0.0 && same_bits(&out, &base));
        // The control: the add this rule forbids does change the bits.
        let naive: Vec<f32> = base.iter().map(|b| *b + 0.0).collect();
        assert!(!same_bits(&naive, &base));
    }

    /// N3b: a zero write with a non-zero gate performs the add. The result
    /// equals the base as numbers and loses the sign of a negative zero.
    #[test]
    fn zero_write_with_nonzero_gate_adds() {
        let base = vec![-0.0f32, 1.5];
        let it = item(Shape::Linear, 0.0, vec![0.0, 0.0]);
        let (out, fires, added) = extend(base.clone(), &[&it], &[1.0, 1.0]);
        assert!(added && fires[0].g == 2.0);
        assert!(out.iter().zip(&base).all(|(a, b)| a == b));
        assert!(!same_bits(&out, &base));
    }

    /// The three shapes agree at x = 1 and differ below the threshold.
    #[test]
    fn shapes_match_at_the_insertion_point() {
        for shape in [Shape::Linear, Shape::Shifted, Shape::Hard] {
            assert_eq!(gate(shape, 0.5, 2.0, 1.0), 2.0);
        }
        assert_eq!(gate(Shape::Shifted, 0.5, 2.0, 0.5), 0.0);
        assert_eq!(gate(Shape::Hard, 0.5, 2.0, 0.5), 0.0);
        assert_eq!(gate(Shape::Linear, 0.5, 2.0, 0.5), 1.0);
        assert_eq!(gate(Shape::Shifted, 0.5, 2.0, 0.75), 1.0);
        assert_eq!(gate(Shape::Hard, 0.5, 2.0, 0.75), 1.5);
    }

    /// A non-zero write is the declared sum, rounded once.
    #[test]
    fn nonzero_write_is_the_declared_sum() {
        let a = item(Shape::Linear, 0.0, vec![0.25, -1.0]);
        let b = item(Shape::Shifted, 0.5, vec![1.0, 1.0]);
        let (out, _, added) = extend(vec![1.0, 1.0], &[&a, &b], &[0.75, 9.0]);
        // g_a = 2·0.75 = 1.5; g_b = 2/0.5·0.25 = 1.0.
        assert!(added);
        assert_eq!(out, vec![1.0 + (1.5 * 0.25 + 1.0) as f32, 1.0 + (-1.5 + 1.0) as f32]);
    }
}
