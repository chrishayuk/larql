//! QLM-VINDEX-003 stage B: trained GPT-2 small, the miniature's program with
//! other extents. Needs the local container, so it is ignored by default:
//!
//! ```text
//! LARQL_GPT2_SMALL=.../gpt2.vindex3 LARQL_B5_OUT=.../empty-dir \
//!   cargo test --release -p larql-vindex --test declared_program -- --ignored gpt2_small
//! ```

use std::path::PathBuf;

use larql_models::config::NormType;
use larql_program::kernel::Kernels;
use larql_program::{admit, continuation, Admitted, Budget, Limits, Machine};
use larql_vindex::format::program::{write_program_container, ProgramContainer, ProgramSource};
use larql_vindex::format::vindex3::opplan::exec::reference::ReferenceBackend;
use larql_vindex::format::vindex3::opplan::LayerFfn;

use crate::gpt2::{fed, model, model_at, stepped, Compared, Model, Stages};
use crate::program::{gpt2, Defect, Shape};

const LIMITS: Limits = Limits {
    elements: 1 << 26,
    statements: 10_000,
    depth: 8,
};
const BUDGET: Budget = Budget {
    work_per_step: 1 << 28,
};
const SEED: u64 = 20_261_213;
/// LARQL's `examples/gpt2-interventions/prompt.tokens`.
const PROMPT: [u32; 13] = [
    50256, 12498, 26241, 7545, 8465, 17522, 5405, 11464, 49364, 12498, 26241, 7545, 8465,
];

fn path(var: &str) -> PathBuf {
    PathBuf::from(std::env::var(var).unwrap_or_else(|_| panic!("set {var}")))
}

/// The extents and constants, read from the plan.
fn shape(m: &Model) -> Shape {
    let embedding = m.plan.embedding.as_ref().unwrap();
    let table = &embedding.position.as_ref().unwrap().table;
    let first = &m.plan.layers[0];
    let attention = first.attention.softmax().unwrap();
    let norm = first.pre_attention_norm.as_ref().unwrap();
    let Some(LayerFfn::Dense(ffn)) = &first.ffn else {
        panic!("a dense FFN")
    };
    let last = m.plan.final_norm.as_ref().unwrap();
    for layer in &m.plan.layers {
        let a = layer.attention.softmax().unwrap();
        assert_eq!(a.score_scale, attention.score_scale);
        assert_eq!(a.num_q_heads, a.num_kv_heads);
        for n in [&layer.pre_attention_norm, &layer.pre_ffn_norm] {
            let n = n.as_ref().unwrap();
            assert_eq!(
                (n.kind, n.eps, n.weight_offset),
                (NormType::LayerNorm, norm.eps, 0.0)
            );
        }
    }
    assert_eq!((last.eps, last.weight_offset), (norm.eps, 0.0));
    let output = m.plan.output.as_ref().unwrap();
    assert_eq!(
        output.projection, embedding.table,
        "the head is the embedding"
    );
    assert!(output.multiplier.is_none() && output.softcapping.is_none());
    Shape {
        vocab: embedding.vocab_size,
        positions: table.shape[0],
        width: table.shape[1],
        layers: m.plan.layers.len(),
        heads: attention.num_q_heads,
        inner: ffn.intermediate_size,
        eps: format!("{:?}", norm.eps),
        score_scale: (attention.score_scale as f32).to_string(),
    }
}

/// Four prompts of 8 tokens and one of 128, then 1,025: one generator, in
/// that order.
fn inputs(vocab: usize) -> (Vec<Vec<u32>>, Vec<u32>) {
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
    let short = vec![draw(8), draw(8), draw(8), draw(8), draw(128)];
    (short, draw(1025))
}

fn machine<'a>(admitted: &'a Admitted, m: &Model, kernels: &'a Kernels) -> Machine<'a> {
    Machine::new(admitted, m.operands(), kernels, BUDGET).unwrap()
}

fn timed<T>(what: &str, f: impl FnOnce() -> T) -> T {
    let start = std::time::Instant::now();
    let out = f();
    println!("  {what}: {:.1} s", start.elapsed().as_secs_f64());
    out
}

#[test]
#[ignore = "needs the local trained GPT-2 small container"]
fn gpt2_small_stage_b() {
    let m = model_at(&path("LARQL_GPT2_SMALL"));
    let shape = shape(&m);
    println!(
        "shape: vocab {} positions {} width {} layers {} heads {} inner {} eps {} scale {}",
        shape.vocab,
        shape.positions,
        shape.width,
        shape.layers,
        shape.heads,
        shape.inner,
        shape.eps,
        shape.score_scale
    );
    let admitted = admit(gpt2(&shape, Defect::None), LIMITS).unwrap();
    let kernels = Kernels::none();
    let (short, long) = inputs(shape.vocab);

    // B1
    let mut b1 = Compared::default();
    let mut prompt_reference: Vec<Stages> = Vec::new();
    for (i, tokens) in std::iter::once(PROMPT.to_vec())
        .chain(short.clone())
        .enumerate()
    {
        let (want, refused) = timed(&format!("B1 reference, {} tokens", tokens.len()), || {
            stepped(&m, &ReferenceBackend, &tokens)
        });
        assert_eq!(refused, None);
        let (got, refused) = timed(&format!("B1 program, {} tokens", tokens.len()), || {
            fed(&mut machine(&admitted, &m, &kernels), &tokens)
        });
        assert_eq!(refused, None);
        b1.add(&want, &got);
        if i == 0 {
            prompt_reference = want;
        }
    }
    println!("B1: {b1:?}");

    // B3
    let mut unnoticed = Vec::new();
    for defect in [
        Defect::KeyAndValueExchanged,
        Defect::PositionOffByOne,
        Defect::NormBiasDropped,
        Defect::NormInF32,
        Defect::ScoreScaleRemoved,
        Defect::OneSumDescending,
    ] {
        let wrong = admit(gpt2(&shape, defect), LIMITS).unwrap();
        let (got, refused) = fed(&mut machine(&wrong, &m, &kernels), &PROMPT);
        assert_eq!(refused, None);
        let mut c = Compared::default();
        c.add(&prompt_reference, &got);
        println!("B3 {defect:?}: {c:?}");
        if c.other_bits == 0 {
            unnoticed.push(defect);
        }
    }

    // B4
    let tokens = &short[4];
    let (whole, _) = fed(&mut machine(&admitted, &m, &kernels), tokens);
    let mut first = machine(&admitted, &m, &kernels);
    fed(&mut first, &tokens[..64]);
    let saved = continuation::save(&first, "gpt2-small");
    drop(first);
    let mut second = machine(&admitted, &m, &kernels);
    continuation::load(&mut second, "gpt2-small", &saved).unwrap();
    let (rest, _) = fed(&mut second, &tokens[64..]);
    let mut b4 = Compared::default();
    b4.add(&whole[64..], &rest);
    println!("B4 resumed at 64 of 128: {b4:?}");

    // B5
    let out = path("LARQL_B5_OUT");
    let operands = m.operands();
    timed("B5 write", || {
        write_program_container(
            &out,
            ProgramSource {
                model: "gpt2-small",
                source: serde_json::json!({
                    "from": "transformer-series/models/gpt2.vindex3",
                    "experiment": "QLM-VINDEX-003 stage B",
                }),
                declaration: gpt2(&shape, Defect::None),
                operands: &operands,
                vocabulary: None,
            },
            LIMITS,
        )
        .unwrap()
    });
    let container = ProgramContainer::open(&out, LIMITS).unwrap();
    let read = container.operands().unwrap();
    let same_bytes = read.len() == operands.len()
        && read.iter().all(|(name, v)| {
            let (a, b) = (v.as_f32().unwrap(), operands[name].as_f32().unwrap());
            a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
        });
    println!(
        "B5 {} operands read back with their source's bytes: {same_bytes}",
        read.len()
    );
    let mut from_container = Machine::new(container.admitted(), read, &kernels, BUDGET).unwrap();
    let (got, _) = fed(&mut from_container, &PROMPT);
    let only = |s: &[Stages]| -> Vec<Stages> {
        s.iter()
            .map(|x| Stages::from([("logits".to_string(), x["logits"].clone())]))
            .collect()
    };
    let mut b5 = Compared::default();
    b5.add(&only(&prompt_reference), &only(&got));
    println!("B5 logits from the container: {b5:?}");

    // B6
    let miniature = model();
    let small_ids = admitted.definition_ids();
    let mini = admit(gpt2(&miniature.shape(), Defect::None), LIMITS).unwrap();
    let mut b6 = Vec::new();
    for name in ["project", "softmax", "gelu", "layer_norm", "attend"] {
        let same = small_ids[name] == mini.definition_ids()[name];
        println!(
            "B6 {name}: {}",
            if same { "same id" } else { "different id" }
        );
        b6.push((name, same));
    }

    // B2, last: the longest
    let (want, theirs) = timed("B2 reference, 1,025 tokens", || {
        stepped(&m, &ReferenceBackend, &long)
    });
    let (got, ours) = timed("B2 program, 1,025 tokens", || {
        fed(&mut machine(&admitted, &m, &kernels), &long)
    });
    let mut b2 = Compared::default();
    b2.add(&want, &got);
    println!("B2 1,024 positions: {b2:?}");
    println!("B2 reference refused: {theirs:?}");
    println!("B2 program refused: {ours:?}");

    assert_eq!(b1.other_bits, 0, "B1 {b1:?}");
    assert!(unnoticed.is_empty(), "B3 not noticed: {unnoticed:?}");
    assert_eq!(b4.other_bits, 0, "B4 {b4:?}");
    assert!(same_bytes && b5.other_bits == 0, "B5 {b5:?}");
    for (name, same) in b6 {
        // the gate: these three do not depend on an extent. The other two are reported
        assert!(
            same || !matches!(name, "project" | "softmax" | "gelu"),
            "B6 {name}"
        );
    }
    assert_eq!((want.len(), got.len()), (1024, 1024), "B2 lengths");
    assert!(
        theirs.is_some() && ours.is_some(),
        "B2: both must refuse the 1,025th"
    );
    assert_eq!(b2.other_bits, 0, "B2 {b2:?}");
}
