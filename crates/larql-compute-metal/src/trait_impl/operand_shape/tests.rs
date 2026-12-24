//! Every quantised matvec refuses an operand its kernel would over-read.

use larql_compute::backend::QuantMatVec;

use super::*;
use crate::MetalBackend;

const ROWS: usize = 8;
const COLS: usize = 256;
const POSITIONS: usize = 2;

fn weights(format: QuantFormat) -> Vec<u8> {
    let (block, block_bytes) = format.packed_block_layout().expect("block format");
    vec![0; ROWS * COLS / block * block_bytes]
}

fn short(bytes: &[u8]) -> &[u8] {
    &bytes[..bytes.len() - 1]
}

#[test]
fn k_quant_entry_points_refuse_short_operands() {
    let m = MetalBackend::new().expect("Metal backend must build");
    let (q4k, q6k) = (weights(QuantFormat::Q4_K), weights(QuantFormat::Q6_K));
    let x = vec![0.5f32; COLS];
    let batch = vec![0.5f32; POSITIONS * COLS];

    type MatVec = fn(&MetalBackend, &[u8], &[f32], usize) -> Option<Vec<f32>>;
    let single: [(&str, &[u8], MatVec); 3] = [
        ("q4k_matvec", &q4k, |m, w, x, cols| {
            QuantMatVec::q4k_matvec(m, w, x, ROWS, cols)
        }),
        ("q4k_matvec_stride32", &q4k, |m, w, x, cols| {
            QuantMatVec::q4k_matvec_stride32(m, w, x, ROWS, cols)
        }),
        ("q6k_matvec", &q6k, |m, w, x, cols| {
            QuantMatVec::q6k_matvec(m, w, x, ROWS, cols)
        }),
    ];
    for (name, w, run) in single {
        assert_eq!(run(&m, w, &x, COLS).map(|v| v.len()), Some(ROWS), "{name}");
        assert!(run(&m, short(w), &x, COLS).is_none(), "{name}: weights");
        assert!(run(&m, w, &x[1..], COLS).is_none(), "{name}: input");
        // Part of a block: the kernel would ignore the last column.
        assert!(
            run(&m, w, &x[1..], COLS - 1).is_none(),
            "{name}: partial block"
        );
    }

    assert!(m.q4k_matvec_topk(&q4k, &x, ROWS, COLS, 1).is_some());
    assert!(m.q4k_matvec_topk(short(&q4k), &x, ROWS, COLS, 1).is_none());

    let matmul = |w: &[u8], x: &[f32]| m.q4k_matmul(w, x, ROWS, COLS, POSITIONS);
    assert_eq!(
        matmul(&q4k, &batch).map(|v| v.len()),
        Some(POSITIONS * ROWS)
    );
    assert!(matmul(short(&q4k), &batch).is_none());
    assert!(matmul(&q4k, &x).is_none(), "one position of two");
}

#[test]
fn q4_0_entry_points_refuse_short_operands() {
    let m = MetalBackend::new().expect("Metal backend must build");
    let w = weights(QuantFormat::Q4_0);
    let q8 = vec![1i8; COLS];
    let scales = vec![1.0f32; COLS / larql_models::quant::ggml::LEGACY_BLOCK_ELEMS];
    let batch = vec![0.5f32; POSITIONS * COLS];
    let act = vec![0.5f32; ROWS];

    for (what, w, q8, scales, served) in [
        ("full", w.as_slice(), q8.as_slice(), scales.as_slice(), true),
        ("weights", short(&w), &q8, &scales, false),
        ("input", &w, &q8[1..], &scales, false),
        ("scales", &w, &q8, &scales[1..], false),
    ] {
        let matvec = m.q4_matvec(w, q8, scales, ROWS, COLS);
        assert_eq!(matvec.is_some(), served, "q4_matvec: {what}");
        let topk = m.q4_matvec_topk(w, q8, scales, ROWS, COLS, 1);
        assert_eq!(topk.is_some(), served, "q4_matvec_topk: {what}");
        let top1 = m.q4_matvec_topk1(w, q8, scales, ROWS, COLS);
        assert_eq!(top1.is_some(), served, "q4_matvec_topk1: {what}");
    }

    assert!(m.q4_vecmat(&act, &w, ROWS, COLS).is_some());
    assert!(m.q4_vecmat(&act[1..], &w, ROWS, COLS).is_none());
    assert!(m.q4_vecmat(&act, short(&w), ROWS, COLS).is_none());

    let pair = |gate: &[u8], up: &[u8], x: &[f32]| {
        m.q4_matvec_pair_batch(gate, up, x, POSITIONS, ROWS, COLS)
    };
    assert!(pair(&w, &w, &batch).is_some());
    assert!(pair(short(&w), &w, &batch).is_none());
    assert!(pair(&w, short(&w), &batch).is_none());
    assert!(pair(&w, &w, &batch[1..]).is_none());
}

#[test]
fn a_format_without_blocks_and_an_overflowing_shape_cover_nothing() {
    assert!(!weights_cover(QuantFormat::F32, &[0; 64], 1, 1));
    assert!(!weights_cover(QuantFormat::Q4_K, &[0; 64], usize::MAX, 512));
}
