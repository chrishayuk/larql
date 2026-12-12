//! Does the final layer's exit-row elimination change anything, and what
//! does it save?
//!
//! Two arms over one prepared image, in one process:
//!
//! - `every`: `prefill_prepared_observed` with a sink that discards every
//!   event. It computes every row of the final layer.
//! - `last`: `prefill_prepared`, the production prefill, which stops the
//!   final layer's unread rows once their K/V is stored.
//!
//! `identity` compares the arms bit for bit: the prompt's logits, every
//! stored K/V row, and the logits of a greedy decode on top of each state,
//! whole and chunked. It exits non-zero on the first difference. `time`
//! runs `every / last / every` blocks and reports prefill and decode
//! separately, with the projection ledger's weight bytes per arm; the two
//! controls must agree before a block means anything.
//!
//! Prompts are token ids: a JSON object of name → ids, so the corpora are
//! the caller's and each model is tested on its own tokenization.
//!
//! Usage:
//!   cargo run --release -p larql-vindex --example prefill_exit_row -- \
//!       identity <container> <prompts.json>
//!   cargo run --release -p larql-vindex --example prefill_exit_row -- \
//!       time <container> <prompts.json> <length> [trials] [blocks]

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use larql_vindex::format::vindex3::inspect::inspect_container;
use larql_vindex::format::vindex3::opplan::exec::cpu::ledger::ledger;
use larql_vindex::format::vindex3::opplan::exec::decode::DecodeSession;
use larql_vindex::format::vindex3::opplan::exec::kv::{KvState, RowKvState};
use larql_vindex::format::vindex3::opplan::exec::operands::OperandStore;
use larql_vindex::format::vindex3::opplan::exec::prepared::{ExecutionSlice, PreparedOperands};
use larql_vindex::format::vindex3::opplan::exec::production::ProductionBackend;
use larql_vindex::format::vindex3::opplan::exec::{prefill_prepared, prefill_prepared_observed};
use larql_vindex::format::vindex3::opplan::{plan_component_ops, ComponentOpPlan};

type Failure = Box<dyn std::error::Error>;

const COMPONENT: &str = "target";
/// One row (nothing to skip), two (one skipped), and longer prefixes.
const LENGTHS: [usize; 6] = [1, 2, 3, 17, 64, 200];
/// Where the chunked arm splits its prompt.
const CHUNK: usize = 7;
const DECODE_STEPS: usize = 8;
const DEFAULT_TRIALS: usize = 5;
const DEFAULT_BLOCKS: usize = 3;

#[derive(Clone, Copy, PartialEq)]
enum Arm {
    Every,
    Last,
}

struct Model {
    plan: ComponentOpPlan,
    ops: PreparedOperands,
    backend: ProductionBackend,
}

impl Model {
    fn open(container: &Path) -> Result<Self, Failure> {
        let inspection = inspect_container(container, false)?;
        let outcome = plan_component_ops(&inspection, container, COMPONENT)?;
        let plan = outcome.plan.ok_or("the container's plan does not close")?;
        let store = OperandStore::open(container, &inspection)?;
        let backend = ProductionBackend::new();
        let ops = PreparedOperands::load(&plan, &store, &backend, ExecutionSlice::Full)?;
        Ok(Self { plan, ops, backend })
    }

    fn prefill(&self, arm: Arm, tokens: &[u32], kv: &mut RowKvState) -> Result<Vec<f32>, Failure> {
        let (plan, ops, backend) = (&self.plan, &self.ops, &self.backend);
        let out = match arm {
            Arm::Every => {
                prefill_prepared_observed(plan, ops, tokens, backend, kv, &mut |_| Ok(()))?
            }
            Arm::Last => prefill_prepared(plan, ops, tokens, backend, kv)?,
        };
        Ok(out.logits.ok_or("no output head")?)
    }

    /// Greedy decode from `logits`; the logits of every step.
    fn decode(&self, kv: &mut RowKvState, logits: &[f32]) -> Result<Vec<Vec<f32>>, Failure> {
        let mut session = DecodeSession::over_prepared(&self.plan, &self.ops, &self.backend, kv)?;
        let mut token = argmax(logits);
        let mut steps = Vec::with_capacity(DECODE_STEPS);
        for _ in 0..DECODE_STEPS {
            let logits = session.step(token)?.logits.ok_or("no output head")?;
            token = argmax(&logits);
            steps.push(logits);
        }
        Ok(steps)
    }
}

fn argmax(logits: &[f32]) -> u32 {
    let best = logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1));
    best.map_or(0, |(i, _)| i as u32)
}

fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn same_rows(a: &[Vec<f32>], b: &[Vec<f32>]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| same_bits(x, y))
}

/// Compare the arms over `chunks`; the number of values compared.
fn compare(model: &Model, chunks: &[&[u32]]) -> Result<usize, Failure> {
    let (mut every, mut last) = (RowKvState::default(), RowKvState::default());
    let (mut control, mut candidate) = (Vec::new(), Vec::new());
    let mut compared = 0;
    for tokens in chunks {
        control = model.prefill(Arm::Every, tokens, &mut every)?;
        candidate = model.prefill(Arm::Last, tokens, &mut last)?;
        if !same_bits(&control, &candidate) {
            return Err("logits differ".into());
        }
        compared += control.len();
    }
    if every.position() != last.position() {
        return Err("positions differ".into());
    }
    let decoded = (
        model.decode(&mut every, &control)?,
        model.decode(&mut last, &candidate)?,
    );
    if !same_rows(&decoded.0, &decoded.1) {
        return Err("a later decode step differs".into());
    }
    compared += decoded.0.iter().map(Vec::len).sum::<usize>();
    // Read after decoding, so the rows decoding appended are compared too.
    for layer in 0..model.plan.layers.len() {
        let (ek, ev) = every.rows(layer).to_owned_rows();
        let (lk, lv) = last.rows(layer).to_owned_rows();
        if !same_rows(&ek, &lk) || !same_rows(&ev, &lv) {
            return Err(format!("layer {layer}: stored K/V rows differ").into());
        }
        compared += ek.iter().chain(&ev).map(Vec::len).sum::<usize>();
    }
    Ok(compared)
}

fn identity(model: &Model, prompts: &BTreeMap<String, Vec<u32>>) -> Result<(), Failure> {
    let (mut cases, mut compared) = (0, 0);
    for (name, ids) in prompts {
        for length in LENGTHS.into_iter().filter(|&n| n <= ids.len()) {
            let whole = &ids[..length];
            let at = |what: &str, e: Failure| format!("{name}/{length} ({what}): {e}");
            compared += compare(model, &[whole]).map_err(|e| at("whole", e))?;
            cases += 1;
            if length > CHUNK {
                let (head, tail) = whole.split_at(CHUNK);
                compared += compare(model, &[head, tail]).map_err(|e| at("chunked", e))?;
                cases += 1;
            }
        }
    }
    println!(
        "IDENTICAL cases={cases} values={compared} prompts={}",
        prompts.len()
    );
    Ok(())
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Median prefill ms, median decode ms per token, weight bytes per prefill.
fn arm(model: &Model, arm: Arm, ids: &[u32], trials: usize) -> Result<(f64, f64, u64), Failure> {
    let (mut prefill, mut decode, mut bytes) = (Vec::new(), Vec::new(), 0);
    for _ in 0..trials {
        let mut kv = RowKvState::default();
        let before = ledger().total_bytes();
        let start = Instant::now();
        let logits = model.prefill(arm, ids, &mut kv)?;
        prefill.push(start.elapsed().as_secs_f64() * 1e3);
        bytes = ledger().total_bytes() - before;
        let start = Instant::now();
        model.decode(&mut kv, &logits)?;
        decode.push(start.elapsed().as_secs_f64() * 1e3 / DECODE_STEPS as f64);
    }
    Ok((median(prefill), median(decode), bytes))
}

fn time(model: &Model, ids: &[u32], trials: usize, blocks: usize) -> Result<(), Failure> {
    arm(model, Arm::Every, ids, trials)?;
    arm(model, Arm::Last, ids, trials)?;
    for block in 0..blocks {
        let before = arm(model, Arm::Every, ids, trials)?;
        let candidate = arm(model, Arm::Last, ids, trials)?;
        let after = arm(model, Arm::Every, ids, trials)?;
        println!(
            "{}",
            serde_json::json!({
                "block": block, "tokens": ids.len(), "trials": trials,
                "prefill_ms": [before.0, candidate.0, after.0],
                "decode_ms_per_token": [before.1, candidate.1, after.1],
                "prefill_weight_bytes": [before.2, candidate.2, after.2],
            })
        );
    }
    Ok(())
}

fn main() -> Result<(), Failure> {
    const USAGE: &str = "usage: identity|time <container> <prompts.json> [length trials blocks]";
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [mode, container, prompts, rest @ ..] = args.as_slice() else {
        return Err(USAGE.into());
    };
    let prompts: BTreeMap<String, Vec<u32>> = serde_json::from_slice(&std::fs::read(prompts)?)?;
    let model = Model::open(Path::new(container))?;
    let number = |i: usize, default: usize| rest.get(i).map_or(Ok(default), |s| s.parse());
    match mode.as_str() {
        "identity" => identity(&model, &prompts),
        "time" => {
            let length = number(0, usize::MAX)?;
            let ids = prompts.values().find(|ids| ids.len() >= length);
            let ids = ids.ok_or("no prompt has that many tokens")?;
            let (trials, blocks) = (number(1, DEFAULT_TRIALS)?, number(2, DEFAULT_BLOCKS)?);
            time(&model, &ids[..length], trials, blocks)
        }
        _ => Err(USAGE.into()),
    }
}
