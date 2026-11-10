//! A small harness for Miri: the exact C04-r kernel (scalar path on x86_64, since Miri cannot run NEON), small sizes,
//! and the threading and job-lifetime logic that matters: parallel calls, concurrent callers, nesting, worker panics.
#![allow(dead_code)]
mod kernel {
    include!("common/kernel.rs");
}
use kernel::{q8_0_gemv, FAIL_IN_HELPER, FAIL_N};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

const K: usize = 32;
static FAILPOINT: Mutex<()> = Mutex::new(());

fn pack(n: usize) -> (Vec<u8>, Vec<f32>) {
    let mut s = 0x2545f4914f6cdd1du64;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let mut blocks = vec![];
    for _ in 0..n {
        blocks.extend_from_slice(&(0x2000u16 + (next() % 0x400) as u16).to_le_bytes());
        blocks.extend((0..32).map(|_| next() as u8));
    }
    (blocks, (0..K).map(|i| (i % 7) as f32 / 3.0 - 1.0).collect())
}

fn reference(blocks: &[u8], x: &[f32], n: usize) -> Vec<f32> {
    (0..n)
        .map(|r| {
            let b = r * 34;
            let h = u16::from_le_bytes([blocks[b], blocks[b + 1]]);
            let mut acc = 0.0f32;
            let dd = {
                let (exp, man) = (((h >> 10) & 0x1f) as i32, (h & 0x3ff) as u32);
                (1.0 + man as f32 / 1024.0) * f32::from_bits(((exp - 15 + 127) as u32) << 23)
            };
            for j in 0..32 {
                acc += ((blocks[b + 2 + j] as i8 as f32) * dd) * x[j];
            }
            acc
        })
        .collect()
}

fn pool(t: usize, swallow: bool) -> rayon::ThreadPool {
    let mut b = rayon::ThreadPoolBuilder::new().num_threads(t);
    if swallow {
        b = b.panic_handler(|_| {});
    }
    b.build().unwrap()
}

#[test]
fn parallel_calls_match_the_reference() {
    let n = 1101;
    let (blocks, x) = pack(n);
    let want = reference(&blocks, &x, n);
    let p = pool(3, false);
    for _ in 0..3 {
        let got = p.install(|| q8_0_gemv(&blocks, &x, n, K)).unwrap();
        assert_eq!(got.iter().map(|f| f.to_bits()).collect::<Vec<_>>(), want.iter().map(|f| f.to_bits()).collect::<Vec<_>>());
    }
}

#[test]
fn concurrent_callers_and_nesting_complete() {
    let n = 1105;
    let (blocks, x) = pack(n);
    let want = Arc::new(reference(&blocks, &x, n));
    let (blocks, x) = (Arc::new(blocks), Arc::new(x));
    let p = Arc::new(pool(3, false));
    let hs: Vec<_> = (0..2)
        .map(|_| {
            let (p, b, x, w) = (p.clone(), blocks.clone(), x.clone(), want.clone());
            std::thread::spawn(move || {
                for _ in 0..2 {
                    let got = p.install(|| q8_0_gemv(&b, &x, n, K)).unwrap();
                    assert!(got.iter().zip(w.iter()).all(|(a, b)| a.to_bits() == b.to_bits()));
                }
            })
        })
        .collect();
    for h in hs {
        h.join().unwrap();
    }
    use rayon::prelude::*;
    p.install(|| {
        (0..4).into_par_iter().for_each(|_| {
            let got = q8_0_gemv(&blocks, &x, n, K).unwrap();
            assert!(got.iter().zip(want.iter()).all(|(a, b)| a.to_bits() == b.to_bits()));
        })
    });
}

fn panics(in_helper: bool, swallow: bool) {
    let _g = FAILPOINT.lock().unwrap_or_else(|e| e.into_inner());
    let n = 1100;
    let (blocks, x) = pack(n);
    let p = pool(3, swallow);
    FAIL_N.store(n, Ordering::SeqCst);
    FAIL_IN_HELPER.store(in_helper, Ordering::SeqCst);
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| p.install(|| q8_0_gemv(&blocks, &x, n, K))));
    FAIL_N.store(0, Ordering::SeqCst);
    assert!(r.is_err(), "a worker panic must reach the caller");
    assert!(p.install(|| q8_0_gemv(&blocks, &x, n, K)).is_some(), "and the kernel must still work");
}

#[test]
fn helper_panic_on_a_stock_pool() {
    panics(true, false);
}

#[test]
fn helper_panic_on_a_swallowing_pool() {
    panics(true, true);
}

#[test]
fn caller_panic() {
    panics(false, false);
}
