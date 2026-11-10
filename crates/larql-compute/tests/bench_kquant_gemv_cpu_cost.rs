//! What the speedup costs in CPU, not only in latency. Run explicitly:
//!   cargo test --release -p larql-compute --test bench_kquant_gemv_cpu_cost -- --ignored --nocapture --test-threads=1
//! Compares the baseline kernel with Candidate 4 on (a) back-to-back calls, (b) calls spaced by other work,
//! (c) how much an unrelated, fully busy set of threads slows down while a gemv loop runs beside it.

#[allow(dead_code)]
mod baseline {
    include!("common/baseline_verbatim.rs");
}
#[allow(dead_code)]
mod c04 {
    include!("common/c04_verbatim.rs");
}
#[allow(dead_code)]
mod c04r {
    include!("common/c04r_verbatim.rs");
}
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

type Gemv = fn(&[u8], &[f32], usize, usize) -> Option<Vec<f32>>;

fn cpu_seconds() -> f64 {
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) };
    let tv = |t: libc::timeval| t.tv_sec as f64 + t.tv_usec as f64 * 1e-6;
    tv(ru.ru_utime) + tv(ru.ru_stime)
}

fn pack(n: usize, k: usize) -> (Vec<u8>, Vec<f32>) {
    let mut s = 0x9e3779b97f4a7c15u64;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let mut blocks = Vec::with_capacity(n * (k / 32) * 34);
    for _ in 0..n * (k / 32) {
        blocks.extend_from_slice(&half_bits((next() % 1000) as f32 / 8000.0 + 0.001).to_le_bytes());
        blocks.extend((0..32).map(|_| (next() % 255) as u8));
    }
    (blocks, (0..k).map(|i| (i % 17) as f32 / 9.0 - 0.9).collect())
}

/// binary16 for the small positive normal scales used here.
fn half_bits(v: f32) -> u16 {
    let b = v.to_bits();
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    assert!((1..31).contains(&exp));
    ((exp as u16) << 10) | ((b >> 13) & 0x3ff) as u16
}

const KERNELS: [(&str, Gemv); 3] = [("baseline", baseline::q8_0_gemv), ("candidate 4", c04::q8_0_gemv), ("C04-r", c04r::q8_0_gemv)];
const SHAPES: [(usize, usize); 3] = [(3072, 1024), (1024, 3072), (1024, 1024)];

#[test]
#[ignore]
fn cpu_cost_of_back_to_back_and_spaced_calls() {
    println!("\ncores: {}", std::thread::available_parallelism().unwrap());
    for &(n, k) in &SHAPES {
        let (blocks, x) = pack(n, k);
        for (gap_us, calls) in [(0u64, 6000usize), (500, 1500)] {
            for (name, f) in KERNELS {
                for _ in 0..200 {
                    f(&blocks, &x, n, k).unwrap();
                }
                let (c0, mut busy) = (cpu_seconds(), Duration::ZERO);
                let t0 = Instant::now();
                for _ in 0..calls {
                    let t = Instant::now();
                    std::hint::black_box(f(&blocks, &x, n, k).unwrap());
                    busy += t.elapsed();
                    if gap_us > 0 {
                        std::thread::sleep(Duration::from_micros(gap_us));
                    }
                }
                let (wall, cpu) = (t0.elapsed().as_secs_f64(), cpu_seconds() - c0);
                println!(
                    "n={n:<5} k={k:<5} gap={gap_us:>3}us {name:<11} call={:>7.1}us  cpu/call={:>8.1}us  cores busy={:>5.2}",
                    busy.as_secs_f64() / calls as f64 * 1e6,
                    cpu / calls as f64 * 1e6,
                    cpu / wall
                );
            }
        }
    }
}

/// Fixed work for one victim thread.
fn victim_work() -> f32 {
    let mut a = 1.0f32;
    for i in 0..60_000_000u32 {
        a = a.mul_add(0.999_999, (i & 7) as f32 * 1e-9);
    }
    a
}

fn victims_seconds(threads: usize) -> f64 {
    let t = Instant::now();
    let hs: Vec<_> = (0..threads).map(|_| std::thread::spawn(|| std::hint::black_box(victim_work()))).collect();
    for h in hs {
        h.join().unwrap();
    }
    t.elapsed().as_secs_f64()
}

#[test]
#[ignore]
fn slowdown_of_unrelated_busy_threads_beside_a_gemv_loop() {
    let cores = std::thread::available_parallelism().unwrap().get();
    let (n, k) = (3072, 1024);
    let (blocks, x) = pack(n, k);
    let (blocks, x) = (Arc::new(blocks), Arc::new(x));
    println!();
    for victims in [cores / 2, cores] {
        victims_seconds(victims); // warm
        let alone = (0..3).map(|_| victims_seconds(victims)).fold(f64::MAX, f64::min);
        println!("{victims} unrelated busy threads alone: {alone:.3}s");
        for (name, f) in KERNELS {
            let stop = Arc::new(AtomicBool::new(false));
            let (b, xx, st) = (blocks.clone(), x.clone(), stop.clone());
            let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let cc = calls.clone();
            let looper = std::thread::spawn(move || {
                while !st.load(Ordering::Relaxed) {
                    std::hint::black_box(f(&b, &xx, n, k).unwrap());
                    cc.fetch_add(1, Ordering::Relaxed);
                }
            });
            let with = (0..3).map(|_| victims_seconds(victims)).fold(f64::MAX, f64::min);
            stop.store(true, Ordering::Relaxed);
            looper.join().unwrap();
            println!("  beside a continuous gemv loop ({name:<11}): victims {with:.3}s = {:.2}x slower; gemv calls completed meanwhile: {}", with / alone, calls.load(Ordering::Relaxed));
        }
    }
}
