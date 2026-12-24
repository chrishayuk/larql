//! The norm operand and the ungated, biased FFN against host arithmetic
//! transcribed from the interpreter, and each rows encoder against its
//! single position, bit for bit.

#![cfg(target_os = "macos")]

use larql_compute_metal::lowering::ffn::{
    FfnActivation, FfnScratch, FfnShape, FfnWeights, PlainActivation,
};
use larql_compute_metal::lowering::profile::SingleEncoder;
use larql_compute_metal::lowering::{LoweredMatrix, LoweredNorm, LoweredNormKind};
use larql_compute_metal::MetalBackend;
use larql_models::quant::half::{decode_f16, encode_f16};

const ROWS: usize = 5;
/// Below one simdgroup, off every power of two, and past the threadgroup
/// width, so a thread owns none, one, and several elements.
const WIDTHS: [usize; 4] = [16, 100, 256, 768];
const HIDDEN: usize = 48;
const INTER: usize = 4 * HIDDEN;
/// Large enough that an epsilon outside the root, or a sample variance,
/// shows; the real families declare 1e-5.
const EPS: f32 = 1e-2;
/// Every row is shifted, so a norm that kept the mean is far off.
const MEAN: f32 = 0.75;
const RELATIVE: f64 = 1e-6;
/// The GELU grid: past both tails of f32's `exp(-x²/2)` resolution.
const GELU_SPAN: f32 = 12.0;
const GELU_POINTS: usize = 4801;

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

fn worst(want: &[f64], got: &[f32]) -> f64 {
    assert_eq!(want.len(), got.len());
    want.iter()
        .zip(got)
        .map(|(w, g)| (w - f64::from(*g)).abs())
        .fold(0.0, f64::max)
}

fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

/// The interpreter's norm: epsilon inside the root, population variance,
/// the bias after the gain.
fn host_norm(kind: LoweredNormKind, x: &[f32], w: &[f32], b: Option<&[f32]>, off: f32) -> Vec<f64> {
    let n = x.len() as f64;
    let mean = match kind {
        LoweredNormKind::Rms => 0.0,
        LoweredNormKind::LayerNorm => x.iter().map(|v| f64::from(*v)).sum::<f64>() / n,
    };
    let square = |v: &f32| (f64::from(*v) - mean).powi(2);
    let inv = 1.0 / (x.iter().map(square).sum::<f64>() / n + f64::from(EPS)).sqrt();
    x.iter()
        .zip(w)
        .enumerate()
        .map(|(i, (v, w))| {
            (f64::from(*v) - mean) * inv * f64::from(w + off) + b.map_or(0.0, |b| f64::from(b[i]))
        })
        .collect()
}

#[test]
fn a_norm_matches_the_interpreter_and_its_rows_match_one_position() {
    let gpu = backend();
    for kind in [LoweredNormKind::Rms, LoweredNormKind::LayerNorm] {
        for len in WIDTHS {
            for (biased, offset) in [(false, 0.0), (true, 0.0), (true, 1.0)] {
                let x: Vec<f32> = values(1, ROWS * len).iter().map(|v| v + MEAN).collect();
                let (w, b) = (values(2, len), values(3, len));
                let (w_buf, b_buf) = (
                    gpu.lowering_upload(&w).unwrap(),
                    gpu.lowering_upload(&b).unwrap(),
                );
                let norm = LoweredNorm {
                    kind,
                    weight: &w_buf,
                    bias: biased.then_some(&b_buf),
                    eps: EPS,
                    weight_offset: offset,
                };
                let x_buf = gpu.lowering_upload(&x).unwrap();
                let block = gpu.lowering_scratch(ROWS * len);
                let inputs: Vec<_> = x
                    .chunks_exact(len)
                    .map(|row| (gpu.lowering_upload(row).unwrap(), gpu.lowering_scratch(len)))
                    .collect();
                run(&gpu, |enc| {
                    gpu.encode_norm_rows(enc, &norm, &x_buf, &block, len, ROWS);
                    for (row, out) in &inputs {
                        gpu.encode_norm(enc, &norm, row, out, len);
                    }
                });
                let block = gpu.lowering_readback(&block, ROWS * len).unwrap();
                for (r, (_, out)) in inputs.iter().enumerate() {
                    let at = r * len..(r + 1) * len;
                    let one = gpu.lowering_readback(out, len).unwrap();
                    let what = format!("{kind:?} width {len} biased {biased} row {r}");
                    assert_eq!(bits(&block[at.clone()]), bits(&one), "{what}");
                    let want = host_norm(kind, &x[at], &w, biased.then_some(&b), offset);
                    let off = worst(&want, &one);
                    assert!(off < 4.0 * RELATIVE, "{what} is off by {off:.2e}");
                }
            }
        }
    }
}

fn host_activation(kind: PlainActivation, x: f32) -> f32 {
    match kind {
        PlainActivation::Silu => x / (1.0 + (-x).exp()),
        PlainActivation::GeluTanh => larql_compute::ffn::gelu_tanh(x),
        PlainActivation::Gelu => larql_compute::ffn::gelu_exact(x),
    }
}

/// Relative to the value itself, down the negative tail: an erf fitted to an
/// absolute error passes any absolute bound there and is all noise.
#[test]
fn the_exact_gelu_holds_its_negative_tail_and_is_not_the_tanh_form() {
    let gpu = backend();
    let step = 2.0 * GELU_SPAN / (GELU_POINTS - 1) as f32;
    let x: Vec<f32> = (0..GELU_POINTS)
        .map(|i| i as f32 * step - GELU_SPAN)
        .collect();
    let input = gpu.lowering_upload(&x).unwrap();
    let out = gpu.lowering_scratch(GELU_POINTS);
    run(&gpu, |enc| {
        let pipeline = &gpu.ffn.gelu_exact_pipeline;
        enc.set_compute_pipeline_state(pipeline);
        enc.set_buffer(0, Some(&input), 0);
        enc.set_buffer(1, Some(&out), 0);
        let n = GELU_POINTS as u32;
        enc.set_bytes(2, 4, &n as *const u32 as *const std::ffi::c_void);
        larql_compute_metal::lowering::dispatch_linear(enc, pipeline, GELU_POINTS);
    });
    let got = gpu.lowering_readback(&out, GELU_POINTS).unwrap();
    let mut from_tanh = 0.0f32;
    for (x, got) in x.iter().zip(&got) {
        let want = host_activation(PlainActivation::Gelu, *x);
        // The fit's own 1.2e-7, and rounding x/√2 before exp(-(x/√2)²):
        // a relative error of twice the exponent.
        let bound = f32::EPSILON * (4.0 + 2.0 * x * x) * want.abs();
        assert!(
            (want - got).abs() <= bound,
            "gelu({x}) = {got:e}, want {want:e}"
        );
        from_tanh = from_tanh.max((host_activation(PlainActivation::GeluTanh, *x) - got).abs());
    }
    assert!(from_tanh > 1e-4, "the two GELUs read alike: {from_tanh:e}");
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

#[test]
fn an_ungated_ffn_is_up_bias_activation_down_bias() {
    let gpu = backend();
    let (up, up_buf) = matrix(&gpu, 4, INTER * HIDDEN);
    let (down, down_buf) = matrix(&gpu, 5, HIDDEN * INTER);
    let (norm_w, norm_b) = (values(6, HIDDEN), values(7, HIDDEN));
    let (up_b, down_b) = (values(8, INTER), values(9, HIDDEN));
    let upload = |v: &[f32]| gpu.lowering_upload(v).unwrap();
    let (norm_w_buf, norm_b_buf) = (upload(&norm_w), upload(&norm_b));
    let (up_b_buf, down_b_buf) = (upload(&up_b), upload(&down_b));
    let h = values(10, ROWS * HIDDEN);
    let scratch = |rows: usize| -> [metal::Buffer; 6] {
        [HIDDEN, INTER, INTER, INTER, HIDDEN, HIDDEN].map(|n| gpu.lowering_scratch(rows * n))
    };
    let (block_s, one_s) = (scratch(ROWS), scratch(1));
    fn ffn_scratch(s: &[metal::Buffer; 6]) -> FfnScratch<'_> {
        FfnScratch {
            normed: &s[0],
            gate: &s[1],
            up: &s[2],
            act: &s[3],
            down: &s[4],
        }
    }
    for kind in [
        PlainActivation::Silu,
        PlainActivation::GeluTanh,
        PlainActivation::Gelu,
    ] {
        for biased in [false, true] {
            let w = FfnWeights {
                gate: None,
                up: LoweredMatrix::F16 { bytes: &up_buf },
                down: LoweredMatrix::F16 { bytes: &down_buf },
                up_bias: biased.then_some(&up_b_buf),
                down_bias: biased.then_some(&down_b_buf),
                norm: Some(LoweredNorm {
                    kind: LoweredNormKind::LayerNorm,
                    weight: &norm_w_buf,
                    bias: Some(&norm_b_buf),
                    eps: EPS,
                    weight_offset: 0.0,
                }),
                post_norm: None,
            };
            let shape = FfnShape {
                hidden: HIDDEN,
                intermediate: INTER,
                activation: FfnActivation::Ungated(kind),
                residual_scale: None,
            };
            let h_in = upload(&h);
            let h_out = gpu.lowering_scratch(ROWS * HIDDEN);
            let ones: Vec<_> = h
                .as_chunks::<HIDDEN>()
                .0
                .iter()
                .map(|row| (upload(row), gpu.lowering_scratch(HIDDEN)))
                .collect();
            run(&gpu, |enc| {
                let mut enc = SingleEncoder(enc);
                gpu.encode_plan_ffn_rows(
                    &mut enc,
                    &h_in,
                    &h_out,
                    &w,
                    &ffn_scratch(&block_s),
                    &block_s[5],
                    &shape,
                    ROWS,
                )
                .unwrap();
                for (row, out) in &ones {
                    gpu.encode_plan_ffn(&mut enc, row, out, &w, &ffn_scratch(&one_s), &shape);
                }
            });
            let block = gpu.lowering_readback(&h_out, ROWS * HIDDEN).unwrap();
            for (r, (_, out)) in ones.iter().enumerate() {
                let row = &h[r * HIDDEN..(r + 1) * HIDDEN];
                let normed =
                    host_norm(LoweredNormKind::LayerNorm, row, &norm_w, Some(&norm_b), 0.0);
                let mut act = matvec(&up, &normed);
                for (v, b) in act.iter_mut().zip(&up_b) {
                    let sum = *v + if biased { f64::from(*b) } else { 0.0 };
                    *v = f64::from(host_activation(kind, sum as f32));
                }
                let mut want = matvec(&down, &act);
                for (i, v) in want.iter_mut().enumerate() {
                    *v += f64::from(row[i]) + if biased { f64::from(down_b[i]) } else { 0.0 };
                }
                let what = format!("{kind:?} biased {biased} row {r}");
                let one = gpu.lowering_readback(out, HIDDEN).unwrap();
                let scale = want.iter().fold(1.0f64, |m, v| m.max(v.abs()));
                for (arm, got) in [("one", &one[..]), ("block", &block[r * HIDDEN..][..HIDDEN])] {
                    let off = worst(&want, got) / scale;
                    assert!(off < 10.0 * RELATIVE, "{what} {arm} is off by {off:.2e}");
                }
            }
        }
    }
}

#[test]
fn a_table_row_joins_in_place_at_its_own_offset() {
    let gpu = backend();
    let (x, table) = (values(11, HIDDEN), values(12, ROWS * HIDDEN));
    let (x_buf, table_buf) = (
        gpu.lowering_upload(&x).unwrap(),
        gpu.lowering_upload(&table).unwrap(),
    );
    let row = ROWS - 1;
    run(&gpu, |enc| {
        gpu.encode_table_row_add(enc, &x_buf, &table_buf, row, HIDDEN)
    });
    let want: Vec<f32> = x
        .iter()
        .zip(&table[row * HIDDEN..])
        .map(|(x, p)| x + p)
        .collect();
    let got = gpu.lowering_readback(&x_buf, HIDDEN).unwrap();
    assert_eq!(bits(&got), bits(&want));
}

/// A gate-less FFN given a gate combine has no meaning; it must stop, not
/// read a gate buffer nothing wrote.
#[test]
#[should_panic(expected = "an FFN without a gate takes a plain nonlinearity")]
fn an_ungated_ffn_cannot_carry_a_gate_combine() {
    let gpu = backend();
    let (_, m) = matrix(&gpu, 4, INTER * HIDDEN);
    let b = gpu.lowering_scratch(INTER);
    let w = FfnWeights {
        gate: None,
        up: LoweredMatrix::F16 { bytes: &m },
        down: LoweredMatrix::F16 { bytes: &m },
        up_bias: None,
        down_bias: None,
        norm: Some(LoweredNorm::rms(&b, EPS, 0.0)),
        post_norm: None,
    };
    let s = FfnScratch {
        normed: &b,
        gate: &b,
        up: &b,
        act: &b,
        down: &b,
    };
    let shape = FfnShape {
        hidden: HIDDEN,
        intermediate: INTER,
        activation: FfnActivation::Silu,
        residual_scale: None,
    };
    let cmd = gpu.new_lowering_command_buffer();
    let enc = cmd.new_compute_command_encoder();
    // Metal aborts the process on an encoder released open, so it is closed
    // before the panic is raised again.
    let refused = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        gpu.encode_plan_ffn(&mut SingleEncoder(enc), &b, &b, &w, &s, &shape)
    }));
    enc.end_encoding();
    if let Err(why) = refused {
        std::panic::resume_unwind(why);
    }
}
