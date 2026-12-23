use crate::cpu::ops::KernelShapeError;
use larql_models::quant::ggml::{K_QUANT_BLOCK_ELEMS, Q4_K_BLOCK_BYTES, Q6_K_BLOCK_BYTES};

use super::matvec_f32::{decode_q4k_superblock_into, decode_q6k_superblock_into, dot_256_f32};

/// Amortised Q4_K × f32 matmul: `out[s, r] = sum_k W[r, k] * X[s, k]`.
///
/// `w` is `[rows, hidden]` Q4_K (144-byte super-blocks), `x` is
/// `[seq, hidden]` f32 row-major, `out` is `[seq, rows]` f32 row-major.
///
/// The win over the alternatives prefill could use:
/// * vs `seq ×` [`q4k_matvec_into`]: each weight super-block is decoded to
///   f32 **once** and reused across all `seq` columns, so the Q4_K bytes
///   are read once instead of `seq` times (the per-position matvec loop
///   re-reads every weight `seq` times — ~50× slower than f32 sgemm at
///   long context).
/// * vs dequant-whole-layer + BLAS sgemm: never materialises the full f32
///   weight matrix (4× the bytes of Q4_K), so it skips the per-layer
///   dequant that dominates short-prompt prefill.
///
/// # Panics
/// On a shape the kernel cannot compute (see [`try_q4k_matmul_into`]). A zero
/// matrix would read as a computed answer.
pub fn q4k_matmul_into(
    out: &mut [f32],
    x: &[f32],
    w: &[u8],
    rows: usize,
    hidden: usize,
    seq: usize,
) {
    try_q4k_matmul_into(out, x, w, rows, hidden, seq).unwrap_or_else(|e| panic!("{e}"));
}

/// [`q4k_matmul_into`] with the refusal returned: `hidden` not a whole number
/// of super-blocks, `w` shorter than `rows`, or `out`/`x` not `seq` rows.
/// `out` is untouched on refusal. Zero dims are a valid empty product.
pub(crate) fn try_q4k_matmul_into(
    out: &mut [f32],
    x: &[f32],
    w: &[u8],
    rows: usize,
    hidden: usize,
    seq: usize,
) -> Result<(), KernelShapeError> {
    kquant_matmul_into(
        "q4k_matmul_into",
        out,
        x,
        w,
        rows,
        hidden,
        seq,
        Q4_K_BLOCK_BYTES,
        decode_q4k_superblock_into,
    )
}

/// Amortised Q6_K × f32 matmul — the Q6_K twin of [`q4k_matmul_into`], used for
/// the `down_proj` (Q6_K is the default down format in a q4k vindex). Same
/// `[seq, rows]` output contract; reads the Q6_K weight once instead of
/// dequantising the whole matrix to f32 first. Panics as that function does.
pub fn q6k_matmul_into(
    out: &mut [f32],
    x: &[f32],
    w: &[u8],
    rows: usize,
    hidden: usize,
    seq: usize,
) {
    try_q6k_matmul_into(out, x, w, rows, hidden, seq).unwrap_or_else(|e| panic!("{e}"));
}

/// The Q6_K twin of [`try_q4k_matmul_into`].
pub(crate) fn try_q6k_matmul_into(
    out: &mut [f32],
    x: &[f32],
    w: &[u8],
    rows: usize,
    hidden: usize,
    seq: usize,
) -> Result<(), KernelShapeError> {
    kquant_matmul_into(
        "q6k_matmul_into",
        out,
        x,
        w,
        rows,
        hidden,
        seq,
        Q6_K_BLOCK_BYTES,
        decode_q6k_superblock_into,
    )
}

/// Shared amortised k-quant matmul: `out[s, r] = sum_k W[r, k] * X[s, k]`,
/// `out` is `[seq, rows]` row-major. Each weight super-block is decoded to f32
/// **once** via `decode` and FMA'd across all `seq` columns, so the quantised
/// weight is read once (not `seq×`) and never fully materialised as f32. q4k
/// and q6k differ only in `block_bytes` and the per-block `decode`.
///
/// Shape errors are refused with `out` untouched, as in the matvec siblings.
#[allow(clippy::too_many_arguments)]
fn kquant_matmul_into(
    kernel: &'static str,
    out: &mut [f32],
    x: &[f32],
    w: &[u8],
    rows: usize,
    hidden: usize,
    seq: usize,
    block_bytes: usize,
    decode: impl Fn(&[u8], usize, usize, &mut [f32; 256]) + Sync,
) -> Result<(), KernelShapeError> {
    const ELEMS_PER_BLOCK: usize = K_QUANT_BLOCK_ELEMS;
    let batch = |per_position: usize| seq.saturating_mul(per_position);
    if out.len() != batch(rows) || x.len() != batch(hidden) {
        return Err(KernelShapeError {
            kernel,
            out_len: out.len(),
            rows: batch(rows),
            x_len: x.len(),
            cols: batch(hidden),
            weight_bytes: w.len(),
            needed_bytes: (hidden / ELEMS_PER_BLOCK) * block_bytes * rows,
        });
    }
    KernelShapeError::check(
        kernel,
        rows,
        rows,
        hidden,
        hidden,
        w.len(),
        ELEMS_PER_BLOCK,
        block_bytes,
    )?;
    if rows == 0 || seq == 0 || hidden == 0 {
        out.fill(0.0);
        return Ok(());
    }
    let n_blocks = hidden / ELEMS_PER_BLOCK;
    let row_bytes = n_blocks * block_bytes;

    // Accumulate into a row-major scratch `[rows, seq]` (each row's `seq`
    // outputs contiguous) so the hot loop is row-parallel and write-local;
    // transpose to the `[seq, rows]` contract afterwards. The transpose
    // touches `rows * seq` f32 once — cheap next to the matmul, and it
    // never re-reads the weights.
    let mut tmp = vec![0.0f32; rows * seq];
    const CHUNK_ROWS: usize = 32;
    let x_ref = x;
    let w_ref = w;
    let decode_ref = &decode;
    crate::cpu::spin_pool::par_chunks_mut(&mut tmp, CHUNK_ROWS * seq, |chunk_idx, chunk_slots| {
        let row_base_chunk = chunk_idx * CHUNK_ROWS;
        let mut wf = [0.0f32; ELEMS_PER_BLOCK];
        for local_r in 0..CHUNK_ROWS {
            let r = row_base_chunk + local_r;
            if r >= rows {
                break;
            }
            let out_row = &mut chunk_slots[local_r * seq..local_r * seq + seq];
            let row_base = r * row_bytes;
            for sb in 0..n_blocks {
                decode_ref(w_ref, row_base, sb, &mut wf);
                let x_off = sb * ELEMS_PER_BLOCK;
                for (s, slot) in out_row.iter_mut().enumerate() {
                    let xs = &x_ref[s * hidden + x_off..s * hidden + x_off + ELEMS_PER_BLOCK];
                    // `wf` was decoded once above; dot it against this column.
                    // NEON (8 f32x4 accumulators to hide FMA latency) on
                    // aarch64, portable multi-accumulator fallback elsewhere.
                    *slot += dot_256_f32(&wf, xs);
                }
            }
        }
    });

    for r in 0..rows {
        for s in 0..seq {
            out[s * rows + r] = tmp[r * seq + s];
        }
    }
    Ok(())
}
