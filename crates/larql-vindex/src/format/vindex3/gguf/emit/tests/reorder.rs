//! Rows and columns of an unquantised payload, moved by whole heads.

use super::*;

/// **Row blocks move exactly as the converter's reshape/transpose.**
/// Marker rows, an offset region that must not move, BF16 lattice.
#[test]
fn v_head_rows_move_as_the_reference_reshape_transpose() {
    const K: usize = 2;
    const R: usize = 3;
    const D: usize = 2;
    const OFFSET: usize = 4;
    const COLS: usize = 3;
    let rows = OFFSET + K * R * D;
    // Row i holds the marker value i in every column.
    let mut bytes = Vec::new();
    for i in 0..rows {
        for _ in 0..COLS {
            bytes.extend_from_slice(&f32_to_bf16(i as f32).to_le_bytes());
        }
    }
    let p = plan(
        vec![rows as u64, COLS as u64],
        RepresentationKind::Bf16,
        TYPE_BF16,
        vec![LayoutTransform::ReorderVRows {
            key_heads: K,
            v_per_k: R,
            head_dim: D,
            v_offset_rows: OFFSET,
        }],
        vec![],
        None,
    );
    let out = lower_unquantised(&p, bytes).unwrap();
    let marker = |row: usize| {
        let at = row * COLS * 2;
        bf16_to_f32(u16::from_le_bytes([out[at], out[at + 1]])) as usize
    };
    // The offset region did not move.
    for i in 0..OFFSET {
        assert_eq!(marker(i), i, "row {i} is outside the V region");
    }
    // The V region is in tiled order, exactly as the reference says.
    let grouped: Vec<usize> = (0..K * R * D).collect();
    let tiled = reference_tiled(&grouped, K, R, D);
    for (j, want) in tiled.iter().enumerate() {
        assert_eq!(marker(OFFSET + j), OFFSET + want, "V row {j}");
    }
}

/// **Column blocks move per row, whole heads at a time.** F32 lattice,
/// marker = row·1000 + column.
#[test]
fn v_head_columns_move_as_whole_heads_within_every_row() {
    const K: usize = 2;
    const R: usize = 2;
    const ROWS: usize = 3;
    const HEAD_COLS: usize = 4;
    const COLS: usize = K * R * HEAD_COLS;
    let mut bytes = Vec::new();
    for r in 0..ROWS {
        for c in 0..COLS {
            bytes.extend_from_slice(&((r * 1000 + c) as f32).to_le_bytes());
        }
    }
    let p = plan(
        vec![ROWS as u64, COLS as u64],
        RepresentationKind::F32,
        TYPE_F32,
        vec![LayoutTransform::ReorderVColumnsByGroups {
            key_heads: K,
            v_per_k: R,
            groups_per_head: HEAD_COLS / 16, // not used on a raw lattice
        }],
        vec![],
        None,
    );
    let out = lower_unquantised(&p, bytes).unwrap();
    let read = |r: usize, c: usize| {
        let at = (r * COLS + c) * 4;
        f32::from_le_bytes([out[at], out[at + 1], out[at + 2], out[at + 3]]) as usize
    };
    let cols: Vec<usize> = (0..COLS).collect();
    let want = reference_tiled(&cols, K, R, HEAD_COLS);
    for r in 0..ROWS {
        for (c, w) in want.iter().enumerate() {
            assert_eq!(read(r, c), r * 1000 + w, "row {r} col {c}");
        }
    }
}

/// A V-head reorder whose region runs past the payload is the plan and
/// the tensor disagreeing about the tensor's extent. Refused before a
/// byte moves, on both lattices.
#[test]
fn a_reorder_reaching_past_the_payload_is_refused_on_both_lattices() {
    const K: usize = 2;
    const R: usize = 2;
    const D: usize = 2;
    const COLS: usize = 64;
    let rows = K * R * D;
    let reorder = |v_offset_rows| LayoutTransform::ReorderVRows {
        key_heads: K,
        v_per_k: R,
        head_dim: D,
        v_offset_rows,
    };

    // Unquantised: the plan's shape is right, the payload is one row short.
    let p = plan(
        vec![rows as u64, COLS as u64],
        RepresentationKind::F32,
        TYPE_F32,
        vec![reorder(0)],
        vec![],
        None,
    );
    let short = vec![0u8; (rows - 1) * COLS * 4];
    let err = lower_unquantised(&p, short).unwrap_err().to_string();
    assert!(err.contains("disagree about its extent"), "{err}");

    // Quantised: the pack is whole, the plan's offset pushes the V
    // region past its last row.
    let values: Vec<f32> = (0..rows * COLS).map(|i| i as f32 / 64.0).collect();
    let matrix = quantize(&values, rows, COLS).unwrap();
    let payload = encode(
        &matrix,
        &PackLayout::derive(&[rows, COLS], "t").unwrap(),
        "t",
    )
    .unwrap();
    let p = plan(
        vec![rows as u64, COLS as u64],
        RepresentationKind::Nvfp4,
        TYPE_NVFP4,
        vec![reorder(1)],
        vec![],
        Some("t.scale"),
    );
    let err = lower_quantised(&p, &payload).unwrap_err().to_string();
    assert!(err.contains("disagree about its extent"), "{err}");
}

/// A column reorder needs whole V heads in every row. A width that
/// does not divide is refused with the arithmetic, not truncated.
#[test]
fn a_column_reorder_over_a_width_that_is_not_whole_heads_is_refused() {
    const K: usize = 2;
    const R: usize = 2;
    const COLS: usize = K * R + 1;
    let p = plan(
        vec![1, COLS as u64],
        RepresentationKind::F32,
        TYPE_F32,
        vec![LayoutTransform::ReorderVColumnsByGroups {
            key_heads: K,
            v_per_k: R,
            groups_per_head: 1,
        }],
        vec![],
        None,
    );
    let err = lower_unquantised(&p, f32_bytes((0..COLS).map(|c| c as f32)))
        .unwrap_err()
        .to_string();
    assert!(err.contains(&format!("{COLS} columns")), "{err}");
    assert!(err.contains(&format!("{} V heads", K * R)), "{err}");
}
