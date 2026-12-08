//! Fixed-prefix VERIFY-N economics. Uses the public runtime; no kernel forks.
use std::{error::Error, path::PathBuf, time::Instant};

use clap::Parser;
use larql_compute_metal::MetalBackend;
use larql_inference::vindex3::{open_component, OpenPolicy};
use larql_vindex::format::vindex3::{
    opplan::exec::{
        backend::{WeightFormat, WeightFormats},
        metal_lowered::LoweredSession,
        operands::RepresentationSource,
    },
    represent::nvfp4_pack::DTYPE_NVFP4,
};
use serde_json::{json, Value};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[derive(Parser)]
struct Args {
    #[arg(long)]
    container: PathBuf,
    /// JSON array of real token IDs, including depth + max(rows) + 1 positions.
    #[arg(long)]
    tokens: PathBuf,
    #[arg(long, default_value_t = 512)]
    depth: usize,
    #[arg(long, value_delimiter = ',', default_value = "1,2,4,8")]
    rows: Vec<usize>,
    #[arg(long, default_value_t = 256)]
    samples: usize,
    #[arg(long, default_value_t = 16)]
    warmup: usize,
    #[arg(long, default_value_t = 3)]
    rounds: usize,
    #[arg(long, default_value_t = 16)]
    profile_samples: usize,
    #[arg(long, default_value_t = 0.01)]
    tolerance: f64,
    /// Matches CLI metal-lowered (nvfp4), metal-lowered-f16, or mxfp4.
    #[arg(long, default_value = "nvfp4", value_parser = ["nvfp4", "f16", "mxfp4"])]
    format: String,
}

#[derive(Clone, Copy)]
enum Arm {
    Step,
    Verify(usize),
}

impl Arm {
    fn rows(self) -> usize {
        match self {
            Self::Step => 1,
            Self::Verify(n) => n,
        }
    }
}

fn execute(session: &mut LoweredSession<'_>, arm: Arm, tokens: &[u32]) -> Result<Vec<u32>> {
    Ok(match arm {
        Arm::Step => vec![session.step(tokens[0])?.ok_or("missing output head")?],
        Arm::Verify(n) => session.verify(&tokens[..n])?,
    })
}

/// Truncation is outside the forward timer, and has a separate raw ledger.
fn sample(
    session: &mut LoweredSession<'_>,
    arm: Arm,
    tokens: &[u32],
    expected: &[u32],
    n: usize,
) -> Result<Value> {
    let mark = session.position();
    let mut wall = Vec::with_capacity(n);
    let mut gpu = Vec::with_capacity(n);
    let mut rewind = Vec::with_capacity(n);
    for _ in 0..n {
        let start = Instant::now();
        let ids = execute(session, arm, tokens)?;
        wall.push(start.elapsed().as_secs_f64() * 1e3);
        gpu.push(session.last_gpu_ms());
        if ids != expected[..arm.rows()] {
            return Err(format!("greedy ID mismatch at depth {mark}, rows {}", arm.rows()).into());
        }
        let start = Instant::now();
        session.truncate(mark)?;
        rewind.push(start.elapsed().as_secs_f64() * 1e3);
    }
    let mean = |xs: &[f64]| xs.iter().sum::<f64>() / xs.len() as f64;
    Ok(json!({
        "samples": n, "wall_ms": mean(&wall), "gpu_ms": mean(&gpu),
        "host_residual_ms": mean(&wall) - mean(&gpu),
        "truncate_ms": mean(&rewind), "raw_wall_ms": wall,
        "raw_gpu_ms": gpu, "raw_truncate_ms": rewind,
    }))
}

fn ratio(a: f64, b: f64) -> f64 {
    a.max(b) / a.min(b) - 1.0
}

/// Require three consecutive warmup batch means to agree pairwise.
fn warm(
    session: &mut LoweredSession<'_>,
    arm: Arm,
    tokens: &[u32],
    expected: &[u32],
    args: &Args,
) -> Result<Value> {
    let mut means = Vec::<f64>::new();
    let mut gpu_means = Vec::<f64>::new();
    for _ in 0..20 {
        let s = sample(session, arm, tokens, expected, args.warmup)?;
        means.push(s["wall_ms"].as_f64().ok_or("missing wall time")?);
        gpu_means.push(s["gpu_ms"].as_f64().ok_or("missing GPU time")?);
        if means.len() >= 3 {
            let stable = |values: &[f64]| {
                let tail = &values[values.len() - 3..];
                let low = tail.iter().copied().fold(f64::INFINITY, f64::min);
                let high = tail.iter().copied().fold(0.0, f64::max);
                low > 0.0 && ratio(low, high) <= args.tolerance
            };
            if stable(&means) && stable(&gpu_means) {
                return Ok(json!({"plateau": true, "batch_ms": means, "batch_gpu_ms": gpu_means}));
            }
        }
    }
    Ok(json!({"plateau": false, "batch_ms": means, "batch_gpu_ms": gpu_means}))
}

fn main() -> Result<()> {
    let args = Args::parse();
    if args.rows.is_empty()
        || args.rows.iter().any(|r| ![1, 2, 4, 8].contains(r))
        || args
            .rows
            .iter()
            .enumerate()
            .any(|(i, r)| args.rows[..i].contains(r))
        || args.samples == 0
        || args.warmup == 0
        || args.rounds == 0
        || args.profile_samples == 0
        || !args.tolerance.is_finite()
        || args.tolerance <= 0.0
        || args.tolerance > 0.01
    {
        return Err("rows must be in 1,2,4,8; counts and tolerance must be positive".into());
    }
    let tokens: Vec<u32> = serde_json::from_slice(&std::fs::read(&args.tokens)?)?;
    let widest = *args.rows.iter().max().ok_or("no widths")?;
    let end = args.depth.checked_add(widest + 1).ok_or("depth overflow")?;
    if tokens.len() < end {
        return Err(format!("need at least {end} tokens; got {}", tokens.len()).into());
    }
    // No experimental controls may silently contaminate a run. The driver
    // records every inherited override; ablations are never admitted here.
    for (name, _) in std::env::vars() {
        if name.starts_with("LARQL_ABLATE") || name.starts_with("LARQL_SKIP") {
            return Err(format!("refusing ablation override {name}").into());
        }
    }
    let format = match args.format.as_str() {
        "nvfp4" => WeightFormat::Nvfp4,
        "f16" => WeightFormat::F16,
        _ => WeightFormat::Mxfp4,
    };
    let opened = open_component(
        &args.container,
        "target",
        OpenPolicy {
            want: (args.format == "nvfp4").then(|| DTYPE_NVFP4.to_string()),
            source: RepresentationSource::Auto,
        },
    )?;
    let gpu = MetalBackend::new().ok_or("no Metal device")?;
    let mut keep = Vec::new();
    let mut session = LoweredSession::new(
        &gpu,
        &opened.plan,
        &opened.store,
        WeightFormats::uniform(format),
        end,
        &mut keep,
    )?;
    if session.ablation_active() {
        return Err("ablation active".into());
    }
    let (vocab, _) = session.head_geometry().ok_or("missing output head")?;
    if tokens[..end].iter().any(|&token| token as usize >= vocab) {
        return Err("fixture contains an out-of-vocabulary token ID".into());
    }
    for &token in &tokens[..args.depth] {
        session.step(token)?;
    }
    let block = &tokens[args.depth..end];
    // Serialized single-position execution provides every row's oracle.
    // begin_decode() is intentionally absent: it would run look-ahead and
    // invalidate a teacher-forced, fixed-prefix comparison.
    let mut expected = Vec::new();
    for &token in block {
        expected.push(session.step(token)?.ok_or("missing output head")?);
    }
    session.truncate(args.depth)?;
    for &rows in &args.rows {
        // Every possible rollback boundary, including dropping the whole
        // block, must give the oracle continuation. No timing claim from
        // an execution with the wrong cache semantics.
        for kept in 0..=rows {
            let ids = session.verify(&block[..rows])?;
            if ids != expected[..rows] {
                return Err("verify oracle mismatch".into());
            }
            session.truncate(args.depth + kept)?;
            if session.step(block[kept])? != Some(expected[kept]) {
                return Err(format!("rollback mismatch rows={rows} kept={kept}").into());
            }
            session.truncate(args.depth)?;
        }
    }
    println!(
        "{}",
        json!({"kind": "metadata", "schema": 1,
        "model": opened.model_name, "family": opened.family,
        "container": args.container, "format": args.format, "depth": args.depth,
        "rows": args.rows, "samples": args.samples, "rounds": args.rounds,
        "profile_samples": args.profile_samples,
        "tolerance": args.tolerance, "prefix_ids": &tokens[..args.depth],
        "block_ids": block, "oracle_ids": expected,
        "baseline": "serialized step; no committed decode look-ahead; truncate discards prepared successor",
        "parity": "all rows and every rollback boundary passed"})
    );

    for round in 0..args.rounds {
        // Counterbalance width order across rounds, retaining local brackets.
        let mut widths = args.rows.clone();
        if round % 2 == 1 {
            widths.reverse();
        }
        for rows in widths {
            let mut arms = Vec::new();
            for arm in [Arm::Step, Arm::Verify(rows), Arm::Step] {
                let warmup = warm(&mut session, arm, block, &expected, &args)?;
                let reading = sample(&mut session, arm, block, &expected, args.samples)?;
                arms.push(json!({"warmup": warmup, "reading": reading}));
            }
            let before = arms[0]["reading"]["wall_ms"].as_f64().ok_or("wall")?;
            let after = arms[2]["reading"]["wall_ms"].as_f64().ok_or("wall")?;
            let candidate = arms[1]["reading"]["wall_ms"].as_f64().ok_or("wall")?;
            let gpu_before = arms[0]["reading"]["gpu_ms"].as_f64().ok_or("gpu")?;
            let gpu_after = arms[2]["reading"]["gpu_ms"].as_f64().ok_or("gpu")?;
            let gpu_candidate = arms[1]["reading"]["gpu_ms"].as_f64().ok_or("gpu")?;
            let drift = ratio(before, after);
            let gpu_drift = ratio(gpu_before, gpu_after);
            let valid = drift <= args.tolerance
                && gpu_drift <= args.tolerance
                && gpu_before > 0.0
                && gpu_after > 0.0
                && gpu_candidate > 0.0
                && arms.iter().all(|a| a["warmup"]["plateau"] == true);
            println!(
                "{}",
                json!({"kind": "bracket", "round": round + 1,
                "rows": rows, "depth": args.depth, "arms": arms,
                "control_drift": drift, "instrument_valid": valid,
                "gpu_control_drift": gpu_drift,
                "gpu_block_over_step": if valid { Some(gpu_candidate / ((gpu_before + gpu_after) / 2.0)) } else { None },
                "block_over_step": if valid { Some(candidate / ((before + after) / 2.0)) } else { None },
                "serialized_perfect_acceptance_ceiling": if valid { Some(rows as f64 * ((before + after) / 2.0) / candidate) } else { None },
                "scope": "fixed-prefix replay; external run hygiene still required"})
            );
        }
    }
    // All throughput measurements finish before enabling sampling. Each
    // profile ledger contains exactly one width at exactly one KV depth.
    for arm in std::iter::once(Arm::Step).chain(args.rows.iter().copied().map(Arm::Verify)) {
        session.start_profile();
        let warmup = warm(&mut session, arm, block, &expected, &args)?;
        // Reset the ledger after warmup so it cannot pollute attribution.
        session.start_profile();
        let reading = sample(&mut session, arm, block, &expected, args.profile_samples)?;
        let report = match arm {
            Arm::Step => session.profile_report(),
            Arm::Verify(_) => session.verify_profile_report(),
        }
        .ok_or("missing stage report")?;
        if report.iter().any(|line| line.contains("WARNING")) {
            return Err("stage sample buffer overflow; attribution is incomplete".into());
        }
        println!(
            "{}",
            json!({"kind": "profile", "depth": args.depth,
            "arm": if matches!(arm, Arm::Step) { "step" } else { "verify" },
            "rows": arm.rows(), "reading": reading, "warmup": warmup, "stage_report": report,
            "scope": "attribution only; sampled boundaries drain the pipeline"})
        );
    }
    println!("{}", json!({"kind": "complete"}));
    Ok(())
}
