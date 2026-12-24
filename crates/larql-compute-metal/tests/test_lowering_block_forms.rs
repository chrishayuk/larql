//! The pieces a block other than `h += attn(norm(h)); h += ffn(norm(h))`
//! is built from: a rotary over a prefix of each head, a norm on the
//! residual stream after a write, an FFN reading another stream than it
//! writes to, and a branch or head with no norm before it. Each against
//! host arithmetic, and each rows encoder against its single position.

#![cfg(target_os = "macos")]

use larql_compute_metal::lowering::ffn::{
    FfnActivation, FfnScratch, FfnShape, FfnWeights, PlainActivation,
};
use larql_compute_metal::lowering::head::{HeadScratch, HeadShape, HeadWeights};
use larql_compute_metal::lowering::profile::SingleEncoder;
use larql_compute_metal::lowering::{
    LoweredMatrix, LoweredNorm, LoweredNormKind, PostNorm, PostNormSite, Rotation,
};
use larql_compute_metal::MetalBackend;
use larql_models::quant::half::{decode_f16, encode_f16};

const ROWS: usize = 3;
const HIDDEN: usize = 48;
const INTER: usize = 4 * HIDDEN;
const VOCAB: usize = 80;
const HEADS: usize = 4;
const HEAD_DIM: usize = 16;
const ROTARY_DIM: usize = 4;
const THETA: f64 = 10_000.0;
const BASE_POSITION: usize = 11;
const EPS: f32 = 1e-5;
const RESIDUAL_SCALE: f32 = 0.5;
/// Relative to the largest value compared.
const TOLERANCE: f64 = 1e-5;

fn values(seed: usize, len: usize) -> Vec<f32> {
    (0..len)
        .map(|i| (((i * 31 + seed * 57) % 977) as f32 / 977.0) - 0.5)
        .collect()
}

fn backend() -> MetalBackend {
    MetalBackend::new().expect("Metal backend (shader library must compile)")
}

fn run(gpu: &MetalBackend, encode: impl FnOnce(&metal::ComputeCommandEncoderRef)) {
    let cmd = gpu.new_lowering_command_buffer();
    let enc = cmd.new_compute_command_encoder();
    encode(enc);
    enc.end_encoding();
    cmd.commit();
    cmd.wait_until_completed();
}

fn upload(gpu: &MetalBackend, v: &[f32]) -> metal::Buffer {
    gpu.lowering_upload(v).expect("upload")
}

fn read(gpu: &MetalBackend, b: &metal::Buffer, len: usize) -> Vec<f32> {
    gpu.lowering_readback(b, len).expect("readback")
}

#[track_caller]
fn assert_close(what: &str, want: &[f64], got: &[f32]) {
    assert_eq!(want.len(), got.len(), "{what}");
    let scale = want.iter().fold(1.0f64, |m, v| m.max(v.abs()));
    for (i, (w, g)) in want.iter().zip(got).enumerate() {
        let off = (w - f64::from(*g)).abs() / scale;
        assert!(off < TOLERANCE, "{what}[{i}] is off by {off:.2e}");
    }
}

/// An F16 matrix whose values f16 holds exactly, with its device buffer. The
/// bytes are leaked: the device copy is cached on their address.
fn matrix(gpu: &MetalBackend, seed: usize, len: usize) -> (Vec<f32>, metal::Buffer) {
    let bytes: &'static [u8] = Box::leak(encode_f16(&values(seed, len)).into_boxed_slice());
    (decode_f16(bytes), gpu.lowering_weight(bytes))
}

fn matvec(m: &[f32], x: &[f64]) -> Vec<f64> {
    m.chunks_exact(x.len())
        .map(|row| row.iter().zip(x).map(|(a, b)| f64::from(*a) * b).sum())
        .collect()
}

fn wide(v: &[f32]) -> Vec<f64> {
    v.iter().map(|v| f64::from(*v)).collect()
}

fn host_layer_norm(x: &[f64], weight: &[f32], bias: &[f32]) -> Vec<f64> {
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    let var = x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
    let inv = 1.0 / (var + f64::from(EPS)).sqrt();
    x.iter()
        .zip(weight.iter().zip(bias))
        .map(|(v, (w, b))| (v - mean) * inv * f64::from(*w) + f64::from(*b))
        .collect()
}

#[test]
fn a_rotary_prefix_turns_only_its_own_coordinates() {
    let gpu = backend();
    let x = values(1, ROWS * HEADS * HEAD_DIM);
    let half = ROTARY_DIM / 2;
    let freq: Vec<f64> = (0..half)
        .map(|i| THETA.powf(-2.0 * i as f64 / ROTARY_DIM as f64))
        .collect();
    let table: Vec<f32> = freq.iter().map(|f| *f as f32).collect();
    let (buf, table) = (upload(&gpu, &x), upload(&gpu, &table));
    let rotation = Rotation {
        rotary_dim: ROTARY_DIM,
        amplitude: 1.0,
    };
    run(&gpu, |enc| {
        gpu.encode_rope_rows(
            enc,
            &buf,
            0,
            HEADS,
            HEAD_DIM,
            &table,
            BASE_POSITION,
            rotation,
            ROWS,
        )
    });
    let mut want = wide(&x);
    for (h, head) in want.as_chunks_mut::<HEAD_DIM>().0.iter_mut().enumerate() {
        let position = (BASE_POSITION + h / HEADS) as f64;
        for (i, f) in freq.iter().enumerate() {
            let (sin, cos) = (position * f).sin_cos();
            let (re, im) = (head[i], head[i + half]);
            head[i] = re * cos - im * sin;
            head[i + half] = re * sin + im * cos;
        }
    }
    let got = read(&gpu, &buf, x.len());
    assert_close("rotated heads", &want, &got);
    let (before, after) = (x.as_chunks::<HEAD_DIM>().0, got.as_chunks::<HEAD_DIM>().0);
    for (before, after) in before.iter().zip(after) {
        assert_eq!(before[ROTARY_DIM..], after[ROTARY_DIM..], "past the prefix");
        assert_ne!(before[..ROTARY_DIM], after[..ROTARY_DIM], "the prefix");
    }
}

#[test]
fn a_post_norm_acts_on_the_branch_or_on_the_carrier_as_declared() {
    let gpu = backend();
    let (h, branch) = (values(2, ROWS * HIDDEN), values(3, ROWS * HIDDEN));
    let (w, b) = (values(4, HIDDEN), values(5, HIDDEN));
    let (w_buf, b_buf) = (upload(&gpu, &w), upload(&gpu, &b));
    let one = gpu.lowering_scratch(HIDDEN);
    let many = gpu.lowering_scratch(ROWS * HIDDEN);
    let scale = f64::from(RESIDUAL_SCALE);
    for site in [PostNormSite::Branch, PostNormSite::Carrier] {
        let post = PostNorm {
            norm: LoweredNorm {
                kind: LoweredNormKind::LayerNorm,
                weight: &w_buf,
                bias: Some(&b_buf),
                eps: EPS,
                weight_offset: 0.0,
            },
            site,
            scratch: &one,
        };
        let (h_buf, branch_buf) = (upload(&gpu, &h), upload(&gpu, &branch));
        let block = gpu.lowering_scratch(ROWS * HIDDEN);
        let each: Vec<_> = (0..ROWS)
            .map(|r| {
                let at = r * HIDDEN..(r + 1) * HIDDEN;
                (
                    upload(&gpu, &h[at.clone()]),
                    upload(&gpu, &branch[at]),
                    gpu.lowering_scratch(HIDDEN),
                )
            })
            .collect();
        run(&gpu, |enc| {
            gpu.encode_branch_norm_then_residual_rows(
                enc,
                &h_buf,
                &branch_buf,
                &block,
                Some(&post),
                &many,
                HIDDEN,
                ROWS,
                RESIDUAL_SCALE,
            );
            for (h, branch, out) in &each {
                gpu.encode_branch_norm_then_residual(
                    enc,
                    h,
                    branch,
                    out,
                    Some(&post),
                    HIDDEN,
                    RESIDUAL_SCALE,
                );
            }
        });
        let block = read(&gpu, &block, ROWS * HIDDEN);
        for (r, (_, _, out)) in each.iter().enumerate() {
            let at = r * HIDDEN..(r + 1) * HIDDEN;
            let (h, branch) = (wide(&h[at.clone()]), wide(&branch[at.clone()]));
            let add = |branch: &[f64]| -> Vec<f64> {
                h.iter().zip(branch).map(|(h, b)| h + scale * b).collect()
            };
            let want = match site {
                PostNormSite::Branch => add(&host_layer_norm(&branch, &w, &b)),
                PostNormSite::Carrier => host_layer_norm(&add(&branch), &w, &b),
            };
            let got = read(&gpu, out, HIDDEN);
            assert_close(&format!("{site:?} row {r}"), &want, &got);
            assert_eq!(block[at], got, "{site:?} row {r}, block against one");
        }
    }
}

/// `h + down(silu(up(x)))` with no norm anywhere: the branch reads `x`
/// itself, joins a different `h`, and may write over `x`.
#[test]
fn an_ffn_without_a_pre_norm_reads_one_stream_and_joins_another() {
    let gpu = backend();
    let (up, up_buf) = matrix(&gpu, 6, INTER * HIDDEN);
    let (down, down_buf) = matrix(&gpu, 7, HIDDEN * INTER);
    let (x, h) = (values(8, ROWS * HIDDEN), values(9, ROWS * HIDDEN));
    let w = FfnWeights {
        gate: None,
        up: LoweredMatrix::F16 { bytes: &up_buf },
        down: LoweredMatrix::F16 { bytes: &down_buf },
        up_bias: None,
        down_bias: None,
        norm: None,
        post_norm: None,
    };
    let shape = FfnShape {
        hidden: HIDDEN,
        intermediate: INTER,
        activation: FfnActivation::Ungated(PlainActivation::Silu),
        residual_scale: None,
    };
    let slots: Vec<_> = [HIDDEN, INTER, INTER, INTER, HIDDEN, HIDDEN]
        .iter()
        .map(|n| gpu.lowering_scratch(ROWS * n))
        .collect();
    let s = FfnScratch {
        normed: &slots[0],
        gate: &slots[1],
        up: &slots[2],
        act: &slots[3],
        down: &slots[4],
    };
    let (x_buf, h_buf) = (upload(&gpu, &x), upload(&gpu, &h));
    let each: Vec<_> = (0..ROWS)
        .map(|r| {
            let at = r * HIDDEN..(r + 1) * HIDDEN;
            (upload(&gpu, &x[at.clone()]), upload(&gpu, &h[at]))
        })
        .collect();
    run(&gpu, |enc| {
        let mut enc = SingleEncoder(enc);
        gpu.encode_plan_ffn_rows_from(
            &mut enc, &x_buf, &h_buf, &x_buf, &w, &s, &slots[5], &shape, ROWS,
        )
        .expect("the block encodes");
        for (x, h) in &each {
            gpu.encode_plan_ffn_from(&mut enc, x, h, x, &w, &s, &shape);
        }
    });
    let block = read(&gpu, &x_buf, ROWS * HIDDEN);
    for (r, (out, _)) in each.iter().enumerate() {
        let at = r * HIDDEN..(r + 1) * HIDDEN;
        let act: Vec<f64> = matvec(&up, &wide(&x[at.clone()]))
            .iter()
            .map(|v| v / (1.0 + (-v).exp()))
            .collect();
        let want: Vec<f64> = matvec(&down, &act)
            .iter()
            .zip(&h[at.clone()])
            .map(|(d, h)| d + f64::from(*h))
            .collect();
        assert_close(&format!("row {r}"), &want, &read(&gpu, out, HIDDEN));
        assert_close(&format!("block row {r}"), &want, &block[at]);
    }
}

#[test]
fn a_head_without_a_final_norm_projects_the_carrier() {
    let gpu = backend();
    let (projection, projection_buf) = matrix(&gpu, 10, VOCAB * HIDDEN);
    let h = values(11, ROWS * HIDDEN);
    let w = HeadWeights {
        projection: LoweredMatrix::F16 {
            bytes: &projection_buf,
        },
        norm: None,
    };
    let shape = HeadShape {
        hidden: HIDDEN,
        vocab: VOCAB,
        multiplier: None,
        softcap: None,
    };
    let (normed, raw) = (
        gpu.lowering_scratch(ROWS * HIDDEN),
        gpu.lowering_scratch(ROWS * VOCAB),
    );
    let s = HeadScratch {
        normed: &normed,
        raw_logits: &raw,
    };
    let (h_buf, first) = (upload(&gpu, &h), upload(&gpu, &h[..HIDDEN]));
    let (block, one) = (
        gpu.lowering_scratch(ROWS * VOCAB),
        gpu.lowering_scratch(VOCAB),
    );
    run(&gpu, |enc| {
        let mut enc = SingleEncoder(enc);
        gpu.encode_head_rows(&mut enc, &h_buf, &block, &w, &s, &shape, ROWS)
            .expect("the block encodes");
        gpu.encode_head(&mut enc, &first, &one, &w, &s, &shape);
    });
    let want: Vec<f64> = h
        .chunks(HIDDEN)
        .flat_map(|row| matvec(&projection, &wide(row)))
        .collect();
    assert_close("block", &want, &read(&gpu, &block, ROWS * VOCAB));
    assert_close("one", &want[..VOCAB], &read(&gpu, &one, VOCAB));
}
