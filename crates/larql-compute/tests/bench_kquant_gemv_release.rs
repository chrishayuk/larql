//! Release validation, in-process: decode streams and unrelated rayon work sharing ONE rayon pool.
//! A "token" is one pass over Qwen3-0.6B's 28 layers of Q8_0 projections (q 2048x1024, k and v 1024x1024, o 1024x2048,
//! gate and up 3072x1024, down 1024x3072), each a gemv. Stream threads are plain threads that call into the global pool,
//! as request threads would. Background work is a loop of short rayon `par_iter` batches (attention-like fork-join).
//!   cargo test --release -p larql-compute --test bench_kquant_gemv_release -- --ignored --nocapture --test-threads=1
//! Report, per kernel: stream tokens/s per stream, background batches/s, each alone and together.

#[allow(dead_code)]
mod baseline {
    include!("common/baseline_verbatim.rs");
}
#[allow(dead_code)]
mod c04 {
    include!("common/c04_verbatim.rs");
}
#[allow(dead_code)]
mod c04r_rev1 {
    include!("common/c04r_rev1_verbatim.rs");
}
#[allow(dead_code)]
mod c04r2 {
    include!("common/c04r2_verbatim.rs");
}
#[allow(dead_code)]
mod v_a5 {
    include!("common/c04r3_a5_verbatim.rs");
}
#[allow(dead_code)]
mod v_a0 {
    include!("common/c04r3_a0_verbatim.rs");
}
#[allow(dead_code)]
mod v_b16 {
    include!("common/c04r3_b16_verbatim.rs");
}
#[allow(dead_code)]
mod v_c {
    include!("common/c04r3_c_verbatim.rs");
}
#[allow(dead_code)]
mod diag {
    include!("common/c04r2_diag_verbatim.rs");
}
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

type Gemv = fn(&[u8], &[f32], usize, usize) -> Option<Vec<f32>>;
const KERNELS: [(&str, Gemv); 4] = [
    ("baseline", baseline::q8_0_gemv),
    ("C04", c04::q8_0_gemv),
    ("C04-r rev1", c04r_rev1::q8_0_gemv),
    ("C04-r2", c04r2::q8_0_gemv),
];
const LAYERS: usize = 28;
/// (rows, columns) of the seven projections in one layer.
const OPS: [(usize, usize); 7] = [(2048, 1024), (1024, 1024), (1024, 1024), (1024, 2048), (3072, 1024), (3072, 1024), (1024, 3072)];
const WINDOW: Duration = Duration::from_secs(4);

fn cpu_seconds() -> f64 {
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) };
    let tv = |t: libc::timeval| t.tv_sec as f64 + t.tv_usec as f64 * 1e-6;
    tv(ru.ru_utime) + tv(ru.ru_stime)
}

fn pack(n: usize, k: usize, salt: u64) -> Vec<u8> {
    let mut s = 0x9e3779b97f4a7c15u64 ^ salt;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let mut blocks = Vec::with_capacity(n * (k / 32) * 34);
    for _ in 0..n * (k / 32) {
        let exp = 5 + (next() % 8) as u16;
        blocks.extend_from_slice(&((exp << 10) | (next() & 0x3ff) as u16).to_le_bytes());
        blocks.extend((0..32).map(|_| next() as u8));
    }
    blocks
}

struct Model {
    layers: Vec<Vec<Vec<u8>>>,
    xs: Vec<Vec<f32>>,
}

fn model() -> Arc<Model> {
    let layers = (0..LAYERS).map(|l| OPS.iter().enumerate().map(|(i, &(n, k))| pack(n, k, (l * 7 + i) as u64)).collect()).collect();
    let xs = [1024usize, 2048, 1024 * 3].iter().map(|&k| (0..k).map(|i| (i % 13) as f32 / 7.0 - 0.9).collect()).collect();
    Arc::new(Model { layers, xs })
}

fn token(f: Gemv, m: &Model) -> f32 {
    let mut sink = 0.0;
    for layer in &m.layers {
        for (i, &(n, k)) in OPS.iter().enumerate() {
            let x = &m.xs[match k { 1024 => 0, 2048 => 1, _ => 2 }][..k];
            sink += std::hint::black_box(f(&layer[i], x, n, k).unwrap())[0];
        }
    }
    sink
}

/// A short fork-join batch, like an attention head loop.
fn background_batch() {
    (0..64usize).into_par_iter().for_each(|i| {
        let mut a = i as f32;
        for j in 0..30_000u32 {
            a = std::hint::black_box(a.mul_add(0.9999, (j & 3) as f32));
        }
        std::hint::black_box(a);
    });
}

struct Run {
    streams: usize,
    tokens_per_stream_s: f64,
    batches_s: f64,
    cpu_cores: f64,
}

fn run(f: Gemv, m: &Arc<Model>, streams: usize, background: bool) -> Run {
    let stop = Arc::new(AtomicBool::new(false));
    let tokens = Arc::new(AtomicU64::new(0));
    let batches = Arc::new(AtomicU64::new(0));
    let mut handles = vec![];
    for _ in 0..streams {
        let (m, stop, tokens) = (m.clone(), stop.clone(), tokens.clone());
        handles.push(std::thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                std::hint::black_box(token(f, &m));
                tokens.fetch_add(1, Ordering::Relaxed);
            }
        }));
    }
    if background {
        let (stop, batches) = (stop.clone(), batches.clone());
        handles.push(std::thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                background_batch();
                batches.fetch_add(1, Ordering::Relaxed);
            }
        }));
    }
    std::thread::sleep(Duration::from_millis(500)); // warm
    let (t0, c0, n0, b0) = (Instant::now(), cpu_seconds(), tokens.load(Ordering::Relaxed), batches.load(Ordering::Relaxed));
    std::thread::sleep(WINDOW);
    let (dt, dc, dn, db) = (t0.elapsed().as_secs_f64(), cpu_seconds() - c0, tokens.load(Ordering::Relaxed) - n0, batches.load(Ordering::Relaxed) - b0);
    stop.store(true, Ordering::Relaxed);
    for h in handles {
        h.join().unwrap();
    }
    Run { streams, tokens_per_stream_s: if streams > 0 { dn as f64 / dt / streams as f64 } else { 0.0 }, batches_s: db as f64 / dt, cpu_cores: dc / dt }
}

#[test]
#[ignore]
fn bit_identical_tokens_across_kernels() {
    let m = model();
    let want = token(KERNELS[0].1, &m);
    for (name, f) in KERNELS {
        assert_eq!(token(f, &m).to_bits(), want.to_bits(), "{name}");
    }
    println!("\nall kernels produce the same checksum over a full 28-layer token");
}

#[test]
#[ignore]
fn decode_streams_sharing_a_rayon_pool_with_other_work() {
    let m = model();
    println!("\ncores: {}   token = {} layers x {} projections   window {}s", std::thread::available_parallelism().unwrap(), LAYERS, OPS.len(), WINDOW.as_secs());
    println!("{:<11} {:>7} {:>11} {:>16} {:>14} {:>11}", "kernel", "streams", "background", "tok/s per stream", "total tok/s", "bg batch/s");
    for (name, f) in KERNELS {
        let bg_alone = run(f, &m, 0, true);
        println!("{name:<11} {:>7} {:>11} {:>16} {:>14} {:>11.0}   cores busy {:.1}", 0, "alone", "-", "-", bg_alone.batches_s, bg_alone.cpu_cores);
        for streams in [1usize, 2, 4, 8] {
            let alone = run(f, &m, streams, false);
            println!("{name:<11} {:>7} {:>11} {:>16.2} {:>14.2} {:>11}   cores busy {:.1}", streams, "none", alone.tokens_per_stream_s, alone.tokens_per_stream_s * streams as f64, "-", alone.cpu_cores);
            let with = run(f, &m, streams, true);
            println!(
                "{name:<11} {:>7} {:>11} {:>16.2} {:>14.2} {:>11.0}   cores busy {:.1}   (stream x{:.2}, background x{:.2} of alone)",
                with.streams, "running", with.tokens_per_stream_s, with.tokens_per_stream_s * streams as f64, with.batches_s, with.cpu_cores,
                with.tokens_per_stream_s / alone.tokens_per_stream_s, with.batches_s / bg_alone.batches_s
            );
        }
    }
}

const SCREEN: [(&str, Gemv); 6] = [
    ("baseline", baseline::q8_0_gemv),
    ("C04-r2", c04r2::q8_0_gemv),
    ("A: linger 5us", v_a5::q8_0_gemv),
    ("A: linger 0", v_a0::q8_0_gemv),
    ("B: yield/16", v_b16::q8_0_gemv),
    ("C: half pool", v_c::q8_0_gemv),
];

/// Quick screen of scheduling variants: background retention and decode speed at 1, 4 and 8 streams.
#[test]
#[ignore]
fn variant_screen() {
    let m = model();
    let want = token(SCREEN[0].1, &m);
    println!("\n{:<16} {:>7} {:>16} {:>11} {:>10}", "variant", "streams", "tok/s per stream", "bg batch/s", "bg kept");
    for (name, f) in SCREEN {
        assert_eq!(token(f, &m).to_bits(), want.to_bits(), "{name} changed the result");
        let bg_alone = run(f, &m, 0, true).batches_s;
        for streams in [1usize, 4, 8] {
            let with = run(f, &m, streams, true);
            println!("{name:<16} {:>7} {:>16.2} {:>11.0} {:>9.0}%", streams, with.tokens_per_stream_s, with.batches_s, 100.0 * with.batches_s / bg_alone);
        }
    }
}

#[test]
#[ignore]
fn diagnose_starvation() {
    use std::sync::atomic::Ordering::Relaxed;
    let m = model();
    for background in [false, true] {
        for c in [&diag::DIAG_EXPIRED, &diag::DIAG_EXEC, &diag::DIAG_IDLE, &diag::DIAG_JOINS, &diag::DIAG_HELPERS, &diag::DIAG_FALLBACK] {
            c.store(0, Relaxed);
        }
        let r = run(diag::q8_0_gemv, &m, 1, background);
        println!(
            "\n1 stream, background={background}: {:.1} tok/s, bg {:.0} batches/s\n  helper entries {}  job joins {}  exits: linger expired {}  yield executed other work {}  yield idle (stayed) {}  concurrent-gemv fallbacks {}",
            r.tokens_per_stream_s, r.batches_s, diag::DIAG_HELPERS.load(Relaxed), diag::DIAG_JOINS.load(Relaxed), diag::DIAG_EXPIRED.load(Relaxed), diag::DIAG_EXEC.load(Relaxed), diag::DIAG_IDLE.load(Relaxed), diag::DIAG_FALLBACK.load(Relaxed)
        );
    }
}

/// Sweep the helpers' linger time on one kernel build: is there a setting that keeps decode fast and leaves the pool usable?
#[test]
#[ignore]
fn linger_sweep() {
    let m = model();
    println!("\n{:>9} {:>7} {:>16} {:>11} {:>8}", "linger us", "streams", "tok/s per stream", "bg batch/s", "bg kept");
    let bg_alone = run(diag::q8_0_gemv, &m, 0, true).batches_s;
    for us in [0u64, 1, 2, 3, 5, 8, 12, 18, 25] {
        diag::LINGER_US.store(us, Ordering::Relaxed);
        for streams in [1usize, 4, 8] {
            let r = run(diag::q8_0_gemv, &m, streams, true);
            println!("{us:>9} {streams:>7} {:>16.2} {:>11.0} {:>7.0}%", r.tokens_per_stream_s, r.batches_s, 100.0 * r.batches_s / bg_alone);
        }
    }
}

/// Does handing the CPU back to the OS while resident (without leaving) let unrelated work through? Linger fixed at 25 us.
#[test]
#[ignore]
fn os_yield_experiment() {
    let m = model();
    diag::LINGER_US.store(25, Ordering::Relaxed);
    println!("\n{:>14} {:>7} {:>16} {:>11} {:>8}", "OS yield every", "streams", "tok/s per stream", "bg batch/s", "bg kept");
    diag::OS_YIELD_EVERY.store(0, Ordering::Relaxed);
    let bg_alone = run(diag::q8_0_gemv, &m, 0, true).batches_s;
    for every in [0usize, 1, 4, 16, 64] {
        diag::OS_YIELD_EVERY.store(every, Ordering::Relaxed);
        for streams in [1usize, 4, 8] {
            let r = run(diag::q8_0_gemv, &m, streams, true);
            println!("{every:>14} {streams:>7} {:>16.2} {:>11.0} {:>7.0}%", r.tokens_per_stream_s, r.batches_s, 100.0 * r.batches_s / bg_alone);
        }
    }
}

/// Where does a background batch's time go while a decode stream runs? Pickup = call -> first task starts. Span = first task starts -> last ends.
fn timed_batch() -> (f64, f64, f64) {
    let t0 = Instant::now();
    let first = AtomicU64::new(u64::MAX);
    let last = AtomicU64::new(0);
    (0..64usize).into_par_iter().for_each(|i| {
        let s = t0.elapsed().as_nanos() as u64;
        first.fetch_min(s, Ordering::Relaxed);
        let mut a = i as f32;
        for j in 0..30_000u32 {
            a = std::hint::black_box(a.mul_add(0.9999, (j & 3) as f32));
        }
        std::hint::black_box(a);
        last.fetch_max(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    });
    let total = t0.elapsed().as_nanos() as u64;
    let (f, l) = (first.load(Ordering::Relaxed), last.load(Ordering::Relaxed));
    (f as f64 / 1e3, (l - f) as f64 / 1e3, (total - l) as f64 / 1e3)
}

fn pct(v: &mut Vec<f64>, p: f64) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() - 1) as f64 * p) as usize]
}

#[test]
#[ignore]
fn background_batch_anatomy() {
    let m = model();
    println!("\n{:<26} {:>8} {:>13} {:>13} {:>13} {:>13}", "case", "batches", "pickup p50 us", "pickup p99 us", "span p50 us", "span p99 us");
    for (name, f, linger) in [("C04-r2 (linger 25)", diag::q8_0_gemv as Gemv, 25u64), ("linger 0", diag::q8_0_gemv as Gemv, 0)] {
        diag::LINGER_US.store(linger, Ordering::Relaxed);
        for streams in [0usize, 1, 4] {
            let stop = Arc::new(AtomicBool::new(false));
            let mut hs = vec![];
            for _ in 0..streams {
                let (m, stop) = (m.clone(), stop.clone());
                hs.push(std::thread::spawn(move || {
                    while !stop.load(Ordering::Relaxed) {
                        std::hint::black_box(token(f, &m));
                    }
                }));
            }
            std::thread::sleep(Duration::from_millis(300));
            let (mut pick, mut span, mut tail) = (vec![], vec![], vec![]);
            let t = Instant::now();
            while t.elapsed() < Duration::from_secs(4) && pick.len() < 3000 {
                let (p, s, tl) = timed_batch();
                pick.push(p);
                span.push(s);
                tail.push(tl);
            }
            stop.store(true, Ordering::Relaxed);
            for h in hs {
                h.join().unwrap();
            }
            println!("{:<26} {:>8} {:>13.0} {:>13.0} {:>13.0} {:>13.0}   tail-after-last-task p50 {:.0} us  p99 {:.0} us  max {:.0} us", format!("{name}, {streams} stream(s)"), pick.len(), pct(&mut pick.clone(), 0.5), pct(&mut pick, 0.99), pct(&mut span.clone(), 0.5), pct(&mut span, 0.99), pct(&mut tail.clone(), 0.5), pct(&mut tail.clone(), 0.99), pct(&mut tail, 1.0));
        }
    }
}

/// No kernel at all: plain threads spin at 100% while background fork-join batches run. If the tail after the last task
/// is as bad as with resident helpers, the delay is OS scheduling under oversubscription, not rayon or this kernel.
#[test]
#[ignore]
fn spinners_only_anatomy() {
    println!("\n{:<26} {:>8}   tail-after-last-task p50 / p99 / max (us)", "plain spinning threads", "batches");
    for hogs in [0usize, 8, 15, 16, 24] {
        let stop = Arc::new(AtomicBool::new(false));
        let hs: Vec<_> = (0..hogs)
            .map(|_| {
                let stop = stop.clone();
                std::thread::spawn(move || {
                    while !stop.load(Ordering::Relaxed) {
                        std::hint::spin_loop();
                    }
                })
            })
            .collect();
        std::thread::sleep(Duration::from_millis(300));
        let mut tail = vec![];
        let t = Instant::now();
        while t.elapsed() < Duration::from_secs(4) && tail.len() < 3000 {
            tail.push(timed_batch().2);
        }
        stop.store(true, Ordering::Relaxed);
        for h in hs {
            h.join().unwrap();
        }
        println!("{hogs:<26} {:>8}   {:.0} / {:.0} / {:.0}", tail.len(), pct(&mut tail.clone(), 0.5), pct(&mut tail.clone(), 0.99), pct(&mut tail, 1.0));
    }
}

/// Resident-helper budget sweep (linger 25 us): the cap as a fraction of the pool.
#[test]
#[ignore]
fn resident_budget_sweep() {
    let m = model();
    diag::LINGER_US.store(25, Ordering::Relaxed);
    println!("\n{:>16} {:>7} {:>16} {:>11} {:>8}", "resident cap", "streams", "tok/s per stream", "bg batch/s", "bg kept");
    diag::CAP_DIV.store(0, Ordering::Relaxed);
    let bg_alone = run(diag::q8_0_gemv, &m, 0, true).batches_s;
    for div in [0usize, 2, 4, 8] {
        diag::CAP_DIV.store(div, Ordering::Relaxed);
        let label = if div == 0 { "unlimited".to_string() } else { format!("pool/{div}") };
        for streams in [1usize, 4, 8] {
            let r = run(diag::q8_0_gemv, &m, streams, true);
            println!("{label:>16} {streams:>7} {:>16.2} {:>11.0} {:>7.0}%  (residents now {})", r.tokens_per_stream_s, r.batches_s, 100.0 * r.batches_s / bg_alone, diag::RESIDENT.load(Ordering::SeqCst));
        }
    }
}

/// Helpers on a private rayon pool: does the global pool's fork-join recover?
#[test]
#[ignore]
fn private_helper_pool_experiment() {
    let m = model();
    diag::LINGER_US.store(25, Ordering::Relaxed);
    diag::CAP_DIV.store(0, Ordering::Relaxed);
    let bg_alone = run(diag::q8_0_gemv, &m, 0, true).batches_s;
    println!("\n{:>26} {:>7} {:>16} {:>11} {:>8}   cores busy", "helpers run on", "streams", "tok/s per stream", "bg batch/s", "bg kept");
    for (private, div) in [(false, 0usize), (true, 0), (true, 2), (true, 4)] {
        diag::PRIVATE_POOL.store(private, Ordering::Relaxed);
        diag::CAP_DIV.store(div, Ordering::Relaxed);
        let label = format!("{}{}", if private { "private pool" } else { "global pool" }, if div == 0 { String::new() } else { format!(", cap pool/{div}") });
        for streams in [1usize, 4, 8] {
            let r = run(diag::q8_0_gemv, &m, streams, true);
            println!("{label:>26} {streams:>7} {:>16.2} {:>11.0} {:>7.0}%   {:.1}", r.tokens_per_stream_s, r.batches_s, 100.0 * r.batches_s / bg_alone, r.cpu_cores);
        }
    }
}

/// Run-to-run spread: baseline against linger 0, three repeats at 4 and 8 streams.
#[test]
#[ignore]
fn repeatability_baseline_vs_linger0() {
    let m = model();
    println!("\n{:<10} {:>7} {:>5} {:>16} {:>11} {:>8}", "kernel", "streams", "rep", "tok/s per stream", "bg batch/s", "bg kept");
    for (name, f) in [("baseline", baseline::q8_0_gemv as Gemv), ("linger 0", v_a0::q8_0_gemv as Gemv)] {
        let bg_alone = run(f, &m, 0, true).batches_s;
        for streams in [4usize, 8] {
            for rep in 1..=3 {
                let r = run(f, &m, streams, true);
                println!("{name:<10} {streams:>7} {rep:>5} {:>16.2} {:>11.0} {:>7.0}%", r.tokens_per_stream_s, r.batches_s, 100.0 * r.batches_s / bg_alone);
            }
        }
    }
}

/// Final shared-pool comparison for C04-r3 (linger 0): baseline against C04-r3, alone and with background work, 1/2/4/8 streams.
#[test]
#[ignore]
fn shared_pool_baseline_vs_c04r3() {
    let m = model();
    println!("\n{:<10} {:>7} {:>11} {:>16} {:>11} {:>8}", "kernel", "streams", "background", "tok/s per stream", "bg batch/s", "bg kept");
    for (name, f) in [("baseline", baseline::q8_0_gemv as Gemv), ("C04-r3", v_a0::q8_0_gemv as Gemv)] {
        let bg_alone = run(f, &m, 0, true).batches_s;
        for streams in [1usize, 2, 4, 8] {
            let alone = run(f, &m, streams, false);
            println!("{name:<10} {streams:>7} {:>11} {:>16.2} {:>11} {:>8}", "none", alone.tokens_per_stream_s, "-", "-");
            let with = run(f, &m, streams, true);
            println!("{name:<10} {streams:>7} {:>11} {:>16.2} {:>11.0} {:>7.0}%", "running", with.tokens_per_stream_s, with.batches_s, 100.0 * with.batches_s / bg_alone);
        }
    }
}
