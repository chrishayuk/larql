//! QLM-VINDEX-003 stage C: trained SmolLM2-135M, stage A's program with other
//! extents. Needs the local checkpoint, so it is ignored by default:
//!
//! ```text
//! LARQL_SMOLLM2=.../snapshots/93efa2f0... \
//!   cargo test --release -p larql-vindex --test declared_program -- --ignored smollm
//! ```

use larql_program::kernel::Kernels;
use larql_program::{admit, continuation, Budget, Limits, Machine};

use crate::llama::{declared_with, model_of, stages_of, stepped, Compared, Model, Stages};
use crate::llama_program::{llama, Defect};

const LIMITS: Limits = Limits {
    elements: 1 << 26,
    statements: 20_000,
    depth: 8,
};
const BUDGET: Budget = Budget {
    work_per_step: 1 << 28,
};
const SEED: u64 = 20_261_214;

/// Four of 8, one of 128, one of 512: one generator, in that order.
fn inputs(vocab: usize) -> Vec<Vec<u32>> {
    let mut state = SEED;
    let mut draw = |n: usize| -> Vec<u32> {
        (0..n)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                ((state >> 33) % vocab as u64) as u32
            })
            .collect()
    };
    vec![draw(8), draw(8), draw(8), draw(8), draw(128), draw(512)]
}

fn timed<T>(what: &str, f: impl FnOnce() -> T) -> T {
    let start = std::time::Instant::now();
    let out = f();
    println!("  {what}: {:.1} s", start.elapsed().as_secs_f64());
    out
}

fn compare(m: &Model, tokens: &[u32]) -> Compared {
    let want = timed(&format!("reference, {} tokens", tokens.len()), || {
        stepped(m, tokens)
    });
    let got = timed(&format!("program, {} tokens", tokens.len()), || {
        declared_with(m, Defect::None, tokens, LIMITS, BUDGET)
    });
    let mut c = Compared::default();
    c.add(&want, &got);
    c
}

#[test]
#[ignore = "needs the local SmolLM2-135M checkpoint"]
fn smollm_stage_c() {
    let checkpoint = std::env::var("LARQL_SMOLLM2").expect("set LARQL_SMOLLM2");
    let m = timed("encode", || model_of(std::path::Path::new(&checkpoint)));
    let shape = m.shape();
    println!(
        "shape: vocab {} width {} layers {} heads {} over {} head {} inner {} eps {} offset {} theta {} scale {}",
        shape.vocab, shape.width, shape.layers, shape.q_heads, shape.kv_heads, shape.head,
        shape.inner, shape.eps, shape.gain_offset, shape.theta, shape.score_scale
    );
    let all = inputs(shape.vocab);

    // C1
    let mut c1 = Compared::default();
    for tokens in &all[..5] {
        let c = compare(&m, tokens);
        c1.values += c.values;
        c1.other_bits += c.other_bits;
        c1.largest = c1.largest.max(c.largest);
    }
    println!("C1: {c1:?}");

    // C3
    let want = stepped(&m, &all[0]);
    let mut unnoticed = Vec::new();
    for defect in [
        Defect::KeysOnlyRotated,
        Defect::NeighbouringPairs,
        Defect::PositionOffByOne,
        Defect::FrequenciesInF32,
        Defect::WrongGroup,
        Defect::MeanSubtracted,
        Defect::GateAndUpExchanged,
        Defect::SineNegated,
    ] {
        let mut c = Compared::default();
        c.add(&want, &declared_with(&m, defect, &all[0], LIMITS, BUDGET));
        println!("C3 {defect:?}: {c:?}");
        if c.other_bits == 0 {
            unnoticed.push(defect);
        }
    }

    // C4
    let admitted = admit(llama(&shape, Defect::None), LIMITS).unwrap();
    let kernels = Kernels::none();
    let tokens = &all[4];
    let whole = declared_with(&m, Defect::None, tokens, LIMITS, BUDGET);
    let mut first = Machine::new(&admitted, m.operands(), &kernels, BUDGET).unwrap();
    for &t in &tokens[..64] {
        first.feed(Some(t as usize)).unwrap();
    }
    let saved = continuation::save(&first, "smollm2-135m");
    drop(first);
    let mut second = Machine::new(&admitted, m.operands(), &kernels, BUDGET).unwrap();
    continuation::load(&mut second, "smollm2-135m", &saved).unwrap();
    let rest: Vec<Stages> = tokens[64..]
        .iter()
        .map(|&t| {
            let returned = second.feed(Some(t as usize)).unwrap();
            stages_of(&second, &returned)
        })
        .collect();
    drop(second);
    let mut c4 = Compared::default();
    c4.add(&whole[64..], &rest);
    println!("C4 resumed at 64 of 128: {c4:?}");

    // C5
    let miniature = crate::llama::model_a();
    let a = admit(llama(&miniature.shape(), Defect::None), LIMITS).unwrap();
    let mut c5 = Vec::new();
    for name in [
        "matvec",
        "rotate",
        "softmax",
        "silu_gate",
        "rms_norm",
        "attend",
    ] {
        let same = admitted.definition_ids()[name] == a.definition_ids()[name];
        println!(
            "C5 {name}: {}",
            if same { "same id" } else { "different id" }
        );
        c5.push((name, same));
    }

    // C2, last: the longest
    let c2 = compare(&m, &all[5]);
    println!("C2 512 positions: {c2:?}");

    assert_eq!(c1.other_bits, 0, "C1 {c1:?}");
    assert!(unnoticed.is_empty(), "C3 not noticed: {unnoticed:?}");
    assert_eq!(c4.other_bits, 0, "C4 {c4:?}");
    for (name, same) in c5 {
        assert!(same || matches!(name, "rms_norm" | "attend"), "C5 {name}");
    }
    assert_eq!(c2.other_bits, 0, "C2 {c2:?}");
}
