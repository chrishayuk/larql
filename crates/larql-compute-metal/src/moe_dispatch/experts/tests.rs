//! The pre-selected and pre-staged entry points against a dequantised f32
//! reference: weight format, combine rule, row width, and what they refuse.

use larql_compute::cpu::ops::q4_common::{quantize_q4_k, quantize_q6_k};
use larql_compute::{Activation, MoeGateRule, QuantFormat};

use super::*;

/// Not a multiple of the 256-element block, so stored rows are wider than the
/// hidden state and a kernel reading `hidden` columns uses the wrong stride.
const HIDDEN: usize = 288;
/// Not a multiple either, so the down projection reads padding columns.
const INTER: usize = 300;
const BLOCK: usize = larql_models::quant::ggml::K_QUANT_BLOCK_ELEMS;
const COLS: usize = HIDDEN.next_multiple_of(BLOCK);
const INTER_PADDED: usize = INTER.next_multiple_of(BLOCK);
const TOP_K: usize = 2;
const WEIGHTS: [f32; TOP_K] = [0.7, 0.3];

/// Relative error allowed for reduction order alone. Both sides read the same
/// dequantised weights.
const TOLERANCE: f32 = 1e-3;

type Expert = (Vec<u8>, Vec<u8>);
type Quantise = fn(&[f32]) -> Vec<u8>;

fn metal() -> MetalBackend {
    MetalBackend::new().expect("Metal backend must build")
}

/// `rows` rows of `cols` values, each padded with zeros to `stored`.
fn rows(rows: usize, cols: usize, stored: usize, seed: f32) -> Vec<f32> {
    (0..rows * stored)
        .map(|i| {
            if i % stored < cols {
                // Fast enough to look unstructured, so gate values stay of
                // order one, where SiLU and GELU differ.
                ((i as f32) * 12.9898 + seed).sin() * 0.2
            } else {
                0.0
            }
        })
        .collect()
}

fn experts(quantise: Quantise) -> Vec<Expert> {
    (0..TOP_K)
        .map(|e| {
            let seed = e as f32 * 1.7;
            (
                quantise(&rows(2 * INTER, HIDDEN, COLS, seed)),
                quantise(&rows(HIDDEN, INTER, INTER_PADDED, seed + 0.9)),
            )
        })
        .collect()
}

fn input() -> Vec<f32> {
    (0..HIDDEN).map(|i| (i as f32 * 0.21).cos()).collect()
}

fn scratch(metal: &MetalBackend, format: QuantFormat) -> MoeScratch {
    MoeScratch::new(&metal.bufs, TOP_K, HIDDEN, INTER, format, COLS)
}

fn gemv(w: &[f32], x: &[f32], stored: usize) -> Vec<f32> {
    w.chunks_exact(stored)
        .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum())
        .collect()
}

fn reference(experts: &[Expert], format: QuantFormat, rule: MoeGateRule) -> Vec<f32> {
    let dequantise = |bytes: &[u8], n: usize| match format {
        QuantFormat::Q6_K => larql_models::quant::ggml::dequantize_q6_k(bytes, n),
        _ => larql_models::quant::ggml::dequantize_q4_k(bytes, n),
    };
    let x = input();
    let mut out = vec![0.0f32; HIDDEN];
    for ((gate_up, down), weight) in experts.iter().zip(WEIGHTS) {
        let gate_up = dequantise(gate_up, 2 * INTER * COLS).expect("gate/up bytes");
        let down = dequantise(down, HIDDEN * INTER_PADDED).expect("down bytes");
        let halves = gemv(&gate_up, &x, COLS);
        let (gate, up) = halves.split_at(INTER);
        let act: Vec<f32> = gate
            .iter()
            .zip(up)
            .map(|(g, u)| rule.combine(*g, *u))
            .collect();
        for (acc, v) in out.iter_mut().zip(gemv(&down, &act, INTER_PADDED)) {
            *acc += weight * v;
        }
    }
    out
}

fn worst_relative(got: &[f32], want: &[f32]) -> f32 {
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(scale > 0.0, "an all-zero reference compares nothing");
    got.iter()
        .zip(want)
        .fold(0.0f32, |m, (g, w)| m.max((g - w).abs() / scale))
}

/// One non-generic wrapper, so every supplier shares an instantiation.
fn preselected<'w>(
    metal: &MetalBackend,
    scratch: &MoeScratch,
    rule: MoeGateRule,
    weights: &[f32],
    supply: &dyn Fn(usize) -> Option<(&'w [u8], &'w [u8])>,
) -> Result<Vec<f32>, ExpertBlockRefusal> {
    let ids: Vec<usize> = (0..weights.len()).collect();
    metal.run_experts_preselected_metal(&input(), &ids, weights, rule, scratch, supply)
}

fn supply<'a>(experts: &'a [Expert]) -> impl Fn(usize) -> Option<(&'a [u8], &'a [u8])> {
    |e| {
        experts
            .get(e)
            .map(|(gu, dn)| (gu.as_slice(), dn.as_slice()))
    }
}

fn prestage(metal: &MetalBackend, experts: &[Expert]) -> Vec<(Buffer, Buffer)> {
    experts
        .iter()
        .map(|(gu, dn)| (metal.bufs.uncached_bytes(gu), metal.bufs.uncached_bytes(dn)))
        .collect()
}

/// The layer's own format and combine reach the kernels. The entry point used
/// to run Q4_K kernels and tanh-GELU whatever the layer declared.
#[test]
fn preselected_follows_the_layers_format_and_activation() {
    let metal = metal();
    let arms: [(QuantFormat, Quantise); 2] = [
        (QuantFormat::Q4_K, quantize_q4_k),
        (QuantFormat::Q6_K, quantize_q6_k),
    ];
    for (format, quantise) in arms {
        let experts = experts(quantise);
        let scratch = scratch(&metal, format);
        let rules = [Activation::Silu, Activation::GeluTanh].map(MoeGateRule::Gated);
        let [silu, gelu] = rules.map(|rule| reference(&experts, format, rule));
        assert!(
            worst_relative(&silu, &gelu) > 10.0 * TOLERANCE,
            "the fixture cannot tell the two activations apart"
        );
        for (rule, want) in rules.into_iter().zip([silu, gelu]) {
            let got = preselected(&metal, &scratch, rule, &WEIGHTS, &supply(&experts))
                .expect("a served layer");
            let worst = worst_relative(&got, &want);
            assert!(worst < TOLERANCE, "{format:?} {rule:?}: off by {worst}");
        }
    }
}

/// The per-expert-buffer variant has the same activation and stride duty.
#[test]
fn prestaged_follows_the_layers_activation_and_row_width() {
    let metal = metal();
    let experts = experts(quantize_q4_k);
    let scratch = scratch(&metal, QuantFormat::Q4_K);
    let bufs = prestage(&metal, &experts);
    for activation in [Activation::Silu, Activation::GeluTanh] {
        let rule = MoeGateRule::Gated(activation);
        let got = metal
            .run_experts_prestaged_metal(&input(), &bufs, &WEIGHTS, rule, &scratch)
            .expect("a served layer");
        let worst = worst_relative(&got, &reference(&experts, QuantFormat::Q4_K, rule));
        assert!(worst < TOLERANCE, "{activation:?}: off by {worst}");
    }
}

/// The prestaged variant binds Q4_K kernels only, so a Q6_K store is refused
/// rather than read at Q4_K's stride.
#[test]
fn prestaged_refuses_what_it_cannot_read() {
    let metal = metal();
    let rule = MoeGateRule::Gated(Activation::Silu);
    let q6k = experts(quantize_q6_k);
    let refusal = metal
        .run_experts_prestaged_metal(
            &input(),
            &prestage(&metal, &q6k),
            &WEIGHTS,
            rule,
            &scratch(&metal, QuantFormat::Q6_K),
        )
        .expect_err("Q6_K has no prestaged kernel");
    assert!(refusal.to_string().contains("Q6_K"), "{refusal}");

    let s = scratch(&metal, QuantFormat::Q4_K);
    let good = prestage(&metal, &experts(quantize_q4_k));
    let short = vec![(good[0].0.clone(), metal.bufs.uncached_bytes(&[0u8; 144]))];
    assert!(matches!(
        metal.run_experts_prestaged_metal(&input(), &short, &[1.0], rule, &s),
        Err(ExpertBlockRefusal::ShortExpert {
            expert: 0,
            tensor: "down",
            ..
        })
    ));
    let three = [good[0].clone(), good[1].clone(), good[0].clone()];
    assert_eq!(
        metal.run_experts_prestaged_metal(&input(), &three, &[0.3; 3], rule, &s),
        Err(ExpertBlockRefusal::TooManyExperts { capacity: TOP_K })
    );
}

/// A sum over the experts that happened to resolve is a wrong hidden state.
#[test]
fn preselected_refuses_a_partial_sum() {
    let metal = metal();
    let experts = experts(quantize_q4_k);
    let scratch = scratch(&metal, QuantFormat::Q4_K);
    let rule = MoeGateRule::Gated(Activation::Silu);
    assert_eq!(
        preselected(&metal, &scratch, rule, &WEIGHTS, &|_| None),
        Err(ExpertBlockRefusal::MissingExpert { expert: 0 })
    );
    let missing_second = preselected(&metal, &scratch, rule, &WEIGHTS, &|e| {
        (e == 0).then(|| (experts[0].0.as_slice(), experts[0].1.as_slice()))
    });
    assert_eq!(
        missing_second,
        Err(ExpertBlockRefusal::MissingExpert { expert: 1 })
    );
    let short_down = preselected(&metal, &scratch, rule, &WEIGHTS, &|e| {
        let (gu, dn) = &experts[e];
        Some((gu.as_slice(), &dn[..dn.len() - 1]))
    });
    assert!(matches!(
        short_down,
        Err(ExpertBlockRefusal::ShortExpert { tensor: "down", .. })
    ));
    let too_many = preselected(&metal, &scratch, rule, &[0.3; 3], &|_| {
        Some((experts[0].0.as_slice(), experts[0].1.as_slice()))
    });
    assert_eq!(
        too_many,
        Err(ExpertBlockRefusal::TooManyExperts { capacity: TOP_K })
    );
}

/// An expert with weight zero adds nothing, so a shard need not hold it.
#[test]
fn a_zero_weight_expert_may_be_absent() {
    let metal = metal();
    let experts = experts(quantize_q4_k);
    let scratch = scratch(&metal, QuantFormat::Q4_K);
    let rule = MoeGateRule::Gated(Activation::Silu);
    let alone = preselected(&metal, &scratch, rule, &[0.7], &supply(&experts)).unwrap();
    let with_absent = preselected(&metal, &scratch, rule, &[0.7, 0.0], &supply(&experts[..1]));
    assert_eq!(with_absent, Ok(alone));
    let nothing = preselected(&metal, &scratch, rule, &[0.0], &|_| None);
    assert_eq!(nothing, Ok(vec![0.0; HIDDEN]));
}

/// Asked before any scratch exists: building one for Q5_K panics.
#[test]
fn admission_refuses_layers_the_entry_point_would_get_wrong() {
    let silu = MoeGateRule::Gated(Activation::Silu);
    assert_eq!(admit_preselected_experts(QuantFormat::Q6_K, silu), Ok(()));
    assert!(matches!(
        admit_preselected_experts(QuantFormat::Q5_K, silu),
        Err(ExpertBlockRefusal::UnservedFormat(_))
    ));
    assert!(matches!(
        admit_preselected_experts(QuantFormat::MXFP4, silu),
        Err(ExpertBlockRefusal::FormatNotServedHere { .. })
    ));
    for rule in [
        MoeGateRule::Gated(Activation::ReLU),
        MoeGateRule::ClampedGlu {
            limit: 7.0,
            alpha: 1.702,
        },
    ] {
        assert_eq!(
            admit_preselected_experts(QuantFormat::Q4_K, rule),
            Err(ExpertBlockRefusal::GateRuleNotServed(rule))
        );
    }
}
