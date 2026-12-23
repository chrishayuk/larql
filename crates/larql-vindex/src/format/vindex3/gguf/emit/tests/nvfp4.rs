//! A quantised payload is permuted exactly as its floats are.

use super::*;

/// Decode a GGML NVFP4 stream by its published layout — written here
/// from the spec, sharing nothing with `repack_nvfp4`.
fn decode_ggml(blocks: &[u8], tensor_scale: f32, n: usize) -> Vec<f32> {
    let e2m1 = |c: u8| -> f32 {
        let mag = match c & 0x7 {
            0 => 0.0,
            1 => 0.5,
            2 => 1.0,
            3 => 1.5,
            4 => 2.0,
            5 => 3.0,
            6 => 4.0,
            _ => 6.0,
        };
        if c & 0x8 != 0 {
            -mag
        } else {
            mag
        }
    };
    let ue4m3 = |b: u8| -> f32 {
        let e = (b >> 3) & 0xF;
        let m = (b & 0x7) as f32;
        if e == 0 {
            m / 8.0 * 2f32.powi(-6)
        } else {
            (1.0 + m / 8.0) * 2f32.powi(e as i32 - 7)
        }
    };
    let mut out = vec![0.0f32; n];
    for (block_i, block) in blocks.chunks_exact(36).enumerate() {
        for g in 0..4 {
            let s = ue4m3(block[g]) * tensor_scale;
            for j in 0..8 {
                let byte = block[4 + g * 8 + j];
                out[block_i * 64 + g * 16 + j] = e2m1(byte & 0x0F) * s;
                out[block_i * 64 + g * 16 + j + 8] = e2m1(byte >> 4) * s;
            }
        }
    }
    out
}

/// **The quantised reorder is the same permutation the floats
/// undergo** — decoded element by element on both sides, exactly. The
/// strongest form: if the emitter moved a code without its scale, or a
/// scale without its codes, no byte comparison would need to notice,
/// but the decoded values could not agree.
#[test]
fn nvfp4_row_reorder_decodes_to_the_permuted_reference_exactly() {
    const K: usize = 2;
    const R: usize = 3;
    const D: usize = 2;
    const OFFSET: usize = 4;
    const COLS: usize = 64;
    let rows = OFFSET + K * R * D;
    // Distinct values per row and per group so a moved half is visible.
    let values: Vec<f32> = (0..rows * COLS)
        .map(|i| ((i % 97) as f32 - 48.0) / 7.0)
        .collect();
    let matrix = quantize(&values, rows, COLS).unwrap();
    let layout = PackLayout::derive(&[rows, COLS], "t").unwrap();
    let payload = encode(&matrix, &layout, "t").unwrap();

    let p = plan(
        vec![rows as u64, COLS as u64],
        RepresentationKind::Nvfp4,
        TYPE_NVFP4,
        vec![LayoutTransform::ReorderVRows {
            key_heads: K,
            v_per_k: R,
            head_dim: D,
            v_offset_rows: OFFSET,
        }],
        vec![],
        Some("t.scale"),
    );
    let (blocks, scale) = lower_quantised(&p, &payload).unwrap();
    assert_eq!(
        scale, matrix.tensor_scale,
        "the tensor scale is carried, not recomputed"
    );

    // Reference: decode the source pack, permute the FLOAT rows.
    let mut reference = vec![0.0f32; rows * COLS];
    dequantize_into(&matrix, rows, COLS, &mut reference).unwrap();
    let head_rows: Vec<Vec<f32>> = reference[OFFSET * COLS..]
        .chunks_exact(COLS)
        .map(|r| r.to_vec())
        .collect();
    let tiled = reference_tiled(&head_rows, K, R, D);
    let mut want = reference[..OFFSET * COLS].to_vec();
    for row in tiled {
        want.extend_from_slice(&row);
    }

    let got = decode_ggml(&blocks, scale, rows * COLS);
    assert_eq!(
        got, want,
        "same codes, same scales, permuted rows — exactly"
    );
}

/// The column variant: whole heads of intact 16-element groups.
#[test]
fn nvfp4_column_reorder_decodes_to_the_permuted_reference_exactly() {
    const K: usize = 2;
    const R: usize = 2;
    const ROWS: usize = 3;
    const HEAD_COLS: usize = 32;
    const COLS: usize = K * R * HEAD_COLS; // 128
    let values: Vec<f32> = (0..ROWS * COLS)
        .map(|i| ((i % 89) as f32 - 44.0) / 5.0)
        .collect();
    let matrix = quantize(&values, ROWS, COLS).unwrap();
    let layout = PackLayout::derive(&[ROWS, COLS], "t").unwrap();
    let payload = encode(&matrix, &layout, "t").unwrap();

    let p = plan(
        vec![ROWS as u64, COLS as u64],
        RepresentationKind::Nvfp4,
        TYPE_NVFP4,
        vec![LayoutTransform::ReorderVColumnsByGroups {
            key_heads: K,
            v_per_k: R,
            groups_per_head: HEAD_COLS / 16,
        }],
        vec![],
        Some("t.scale"),
    );
    let (blocks, scale) = lower_quantised(&p, &payload).unwrap();

    let mut reference = vec![0.0f32; ROWS * COLS];
    dequantize_into(&matrix, ROWS, COLS, &mut reference).unwrap();
    let cols: Vec<usize> = (0..COLS).collect();
    let perm = reference_tiled(&cols, K, R, HEAD_COLS);
    let mut want = vec![0.0f32; ROWS * COLS];
    for r in 0..ROWS {
        for c in 0..COLS {
            want[r * COLS + c] = reference[r * COLS + perm[c]];
        }
    }
    assert_eq!(decode_ggml(&blocks, scale, ROWS * COLS), want);

    // And a group accounting that disagrees with the tensor refuses.
    let bad = plan(
        vec![ROWS as u64, COLS as u64],
        RepresentationKind::Nvfp4,
        TYPE_NVFP4,
        vec![LayoutTransform::ReorderVColumnsByGroups {
            key_heads: K,
            v_per_k: R,
            groups_per_head: 1,
        }],
        vec![],
        Some("t.scale"),
    );
    assert!(lower_quantised(&bad, &payload)
        .unwrap_err()
        .to_string()
        .contains("group accounting"));
}
