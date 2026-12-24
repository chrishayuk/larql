//! Gemma 4's shared K/V: the last layers query rows earlier layers made.

use std::sync::Arc;

use super::super::device::LoopDevice;
use super::super::ffn_down_input_admission::NoDownInputBackend;
use super::common::{assert_visible, encoded, max_abs_diff, Encoded, PARITY_TOLERANCE};
use crate::format::vindex3::fixtures_gemma4_shared::*;
use crate::format::vindex3::opplan::exec::backend::{PlanBackend, WeightFormat};
use crate::format::vindex3::opplan::exec::continuation::{
    plan_continuation_geometry, LayerContinuationGeometry,
};
use crate::format::vindex3::opplan::exec::device::DevicePlanBackend;
use crate::format::vindex3::opplan::exec::kv::HistoryRange;
use crate::format::vindex3::opplan::exec::production::ProductionBackend;
use crate::format::vindex3::opplan::exec::reference::ReferenceBackend;
use crate::format::vindex3::opplan::LayerAttention;

type Rows = Vec<Vec<f64>>;

fn matvec(m: &[f32], rows: usize, x: &[f64]) -> Vec<f64> {
    let cols = m.len() / rows;
    assert_eq!(cols, x.len());
    m.chunks_exact(cols)
        .map(|row| row.iter().zip(x).map(|(w, x)| f64::from(*w) * x).sum())
        .collect()
}

fn rms_norm(x: &[f64], weight: Option<&[f32]>) -> Vec<f64> {
    let mean = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let inverse = 1.0 / (mean + SHARED_EPS).sqrt();
    x.iter()
        .enumerate()
        .map(|(i, v)| v * inverse * weight.map_or(1.0, |w| f64::from(w[i])))
        .collect()
}

fn rotate(head: &mut [f64], position: usize, theta: f64) {
    let half = head.len() / 2;
    for i in 0..half {
        let angle = position as f64 * theta.powf(-(i as f64) / half as f64);
        let (a, b) = (head[i], head[i + half]);
        head[i] = a * angle.cos() - b * angle.sin();
        head[i + half] = b * angle.cos() + a * angle.sin();
    }
}

fn heads(x: Vec<f64>, norm: Option<&[f32]>, rope: Option<(usize, f64)>) -> Rows {
    x.chunks_exact(SHARED_HEAD_DIM)
        .map(|head| {
            let mut head = rms_norm(head, norm);
            if let Some((position, theta)) = rope {
                rotate(&mut head, position, theta);
            }
            head
        })
        .collect()
}

fn gelu_tanh(x: f64) -> f64 {
    let scale = (2.0 / std::f64::consts::PI).sqrt();
    0.5 * x * (1.0 + (scale * (x + 0.044715 * x * x * x)).tanh())
}

/// The per-layer input stream as the model runs it, or one mistake.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Stream {
    Declared,
    Skipped,
    /// Added once the layer scalar has been applied.
    AfterScalar,
    /// The per-token table's half alone.
    TableOnly,
    /// Every layer reads the first layer's slice.
    FirstSlice,
}

/// Every layer's slice for one token.
fn slices(s: &StreamWeights, token: usize, embedding: &[f64], stream: Stream) -> Vec<f64> {
    let all = s.width * SHARED_FULL.len();
    let looked_up = &s.table[token * all..][..all];
    let shrink = (SHARED_HIDDEN as f64).sqrt().recip();
    let projected: Vec<f64> = matvec(&s.projection, all, embedding)
        .iter()
        .map(|v| v * shrink)
        .collect();
    let normed = projected
        .chunks_exact(s.width)
        .flat_map(|slice| rms_norm(slice, Some(&s.norm)));
    let keep = if stream == Stream::TableOnly {
        0.0
    } else {
        1.0
    };
    looked_up
        .iter()
        .zip(normed)
        .map(|(t, n)| (f64::from(*t) * (s.width as f64).sqrt() + keep * n) * 0.5f64.sqrt())
        .collect()
}

/// The last position's logits. `sources` says whose rows each layer reads.
fn forward(m: &SharedMiniature, sources: &[Option<usize>]) -> Vec<f32> {
    forward_with(m, sources, Stream::Declared)
}

pub(super) fn forward_with(
    m: &SharedMiniature,
    sources: &[Option<usize>],
    stream: Stream,
) -> Vec<f32> {
    let scale = (SHARED_HIDDEN as f64).sqrt();
    let row = |token: usize| &m.embed[token * SHARED_HIDDEN..][..SHARED_HIDDEN];
    let mut h: Rows = SHARED_TOKENS
        .iter()
        .map(|t| {
            row(*t as usize)
                .iter()
                .map(|v| f64::from(*v) * scale)
                .collect()
        })
        .collect();
    let inputs: Rows = match &m.stream {
        Some(s) => SHARED_TOKENS
            .iter()
            .zip(&h)
            .map(|(t, h)| slices(s, *t as usize, h, stream))
            .collect(),
        None => Vec::new(),
    };
    // Per layer, per position, per head.
    let mut kept: Vec<(Vec<Rows>, Vec<Rows>)> = Vec::new();
    for (index, w) in m.layers.iter().enumerate() {
        let full = SHARED_FULL[index];
        let theta = if full { FULL_THETA } else { SLIDING_THETA };
        let normed: Rows = h.iter().map(|x| rms_norm(x, Some(&w.norms[0]))).collect();
        let kv_rows = SHARED_KV_HEADS * SHARED_HEAD_DIM;
        let own = normed
            .iter()
            .enumerate()
            .map(|(p, x)| {
                (
                    heads(matvec(&w.k, kv_rows, x), Some(&w.k_norm), Some((p, theta))),
                    heads(matvec(&w.v, kv_rows, x), None, None),
                )
            })
            .unzip();
        kept.push(own);
        let (keys, values) = &kept[sources[index].unwrap_or(index)];
        for (p, x) in normed.iter().enumerate() {
            let q_rows = SHARED_Q_HEADS * SHARED_HEAD_DIM;
            let queries = heads(matvec(&w.q, q_rows, x), Some(&w.q_norm), Some((p, theta)));
            let start = if full {
                0
            } else {
                (p + 1).saturating_sub(SHARED_WINDOW)
            };
            let mut mixed = Vec::with_capacity(q_rows);
            for (head, query) in queries.iter().enumerate() {
                let kv = head / (SHARED_Q_HEADS / SHARED_KV_HEADS);
                let scores: Vec<f64> = (start..=p)
                    .map(|s| {
                        query
                            .iter()
                            .zip(&keys[s][kv])
                            .map(|(a, b)| a * b)
                            .sum::<f64>()
                    })
                    .collect();
                let top = scores.iter().copied().fold(f64::MIN, f64::max);
                let weights: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
                let total: f64 = weights.iter().sum();
                mixed.extend((0..SHARED_HEAD_DIM).map(|d| {
                    (start..=p)
                        .zip(&weights)
                        .map(|(s, weight)| weight / total * values[s][kv][d])
                        .sum::<f64>()
                }));
            }
            let out = rms_norm(&matvec(&w.o, SHARED_HIDDEN, &mixed), Some(&w.norms[1]));
            h[p].iter_mut().zip(out).for_each(|(h, d)| *h += d);
            let x = rms_norm(&h[p], Some(&w.norms[2]));
            let gate = matvec(&w.gate, SHARED_INNER, &x);
            let up = matvec(&w.up, SHARED_INNER, &x);
            let inner: Vec<f64> = gate
                .iter()
                .zip(up)
                .map(|(g, u)| gelu_tanh(*g) * u)
                .collect();
            let out = rms_norm(&matvec(&w.down, SHARED_HIDDEN, &inner), Some(&w.norms[3]));
            h[p].iter_mut().zip(out).for_each(|(h, d)| *h += d);
            let scalar = f64::from(w.scalar.unwrap_or(1.0));
            if stream == Stream::AfterScalar {
                h[p].iter_mut().for_each(|v| *v *= scalar);
            }
            if let (Some([gate, project, norm]), true) = (&w.layer_input, stream != Stream::Skipped)
            {
                let width = gate.len() / SHARED_HIDDEN;
                let layer = if stream == Stream::FirstSlice {
                    0
                } else {
                    index
                };
                let gated: Vec<f64> = matvec(gate, width, &h[p])
                    .iter()
                    .zip(&inputs[p][layer * width..])
                    .map(|(g, input)| gelu_tanh(*g) * input)
                    .collect();
                let out = rms_norm(&matvec(project, SHARED_HIDDEN, &gated), Some(norm));
                h[p].iter_mut().zip(out).for_each(|(h, d)| *h += d);
            }
            if stream != Stream::AfterScalar {
                h[p].iter_mut().for_each(|v| *v *= scalar);
            }
        }
    }
    let last = rms_norm(h.last().unwrap(), Some(&m.final_norm));
    matvec(&m.embed, SHARED_VOCAB, &last)
        .iter()
        .map(|v| *v as f32)
        .collect()
}

pub(super) fn run(form: SharedForm) -> Encoded<SharedMiniature> {
    encoded(|dir| miniature_gemma4_shared(dir, form))
}

#[test]
fn readers_attend_over_their_sources_rows_every_way_the_stack_runs() {
    let run = run(SharedForm::default());
    let want = forward(&run.model, &SOURCES);
    run.assert_matches(&SHARED_TOKENS, &want);
    // Each of these fits the shapes.
    for (mistake, sources) in [
        ("each layer's own rows", [None; 6]),
        (
            "the last owning layer of either type",
            [None, None, None, None, Some(3), Some(3)],
        ),
        (
            "the first layer of the type",
            [None, None, None, None, Some(0), Some(1)],
        ),
    ] {
        assert_visible(mistake, &want, &forward(&run.model, &sources));
    }
}

#[test]
fn the_plan_names_each_source_and_accounts_for_the_unused_weights() {
    let run = run(SharedForm::default());
    let geometry = plan_continuation_geometry(&run.plan).unwrap();
    for (layer, source) in SOURCES.iter().enumerate() {
        let op = run.plan.layers[layer].attention.shared_kv();
        assert_eq!(op.map(|op| op.source), *source, "layer {layer}");
        let Some(op) = op else {
            // A source keeps every row: a reader still needs the oldest one
            // in the window after the current position is appended.
            let LayerContinuationGeometry::Kv(kv) = &geometry[layer] else {
                panic!("layer {layer} computes rows and must keep them");
            };
            let read = SOURCES.contains(&Some(layer)) || SHARED_FULL[layer];
            assert_eq!(kv.history == HistoryRange::Full, read, "layer {layer}");
            continue;
        };
        assert_eq!(op.retained.len(), 3, "{:?}", op.retained);
        assert!(matches!(
            geometry[layer],
            LayerContinuationGeometry::Stateless
        ));
    }
}

/// Neither their values nor their presence changes the answer.
#[test]
fn the_unused_weights_are_never_read() {
    let first = run(SharedForm::default());
    let want = forward(&first.model, &SOURCES);
    for form in [
        SharedForm {
            unused_seed: 9,
            ..Default::default()
        },
        SharedForm {
            unused: false,
            ..Default::default()
        },
    ] {
        run(form).assert_matches(&SHARED_TOKENS, &want);
    }
}

#[test]
fn with_no_sharing_declared_every_layer_reads_its_own_rows() {
    let run = run(SharedForm {
        readers: 0,
        ..Default::default()
    });
    let own = forward(&run.model, &[None; 6]);
    run.assert_matches(&SHARED_TOKENS, &own);
    assert!(run
        .plan
        .layers
        .iter()
        .all(|layer| matches!(layer.attention, LayerAttention::Softmax(_))));
    assert!(max_abs_diff(&own, &forward(&run.model, &SOURCES)) > PARITY_TOLERANCE);
}

/// The interpreter's device path: Q and O go to the device, the rows and
/// the glue stay with the host.
#[test]
fn a_device_backend_reads_the_sources_rows_too() {
    let run = run(SharedForm::default());
    let want = forward(&run.model, &SOURCES);
    let device = DevicePlanBackend::new(LoopDevice, "loop-device-shared-kv", WeightFormat::F32);
    assert_runs_on(&run, &device, &want);
    // An executor held behind a pointer forwards the call.
    assert_runs_on(&run, &Arc::new(ProductionBackend::new()), &want);
}

#[cfg(all(feature = "gpu", target_os = "macos"))]
#[test]
fn metal_reads_the_sources_rows_too() {
    let run = run(SharedForm::default());
    let want = forward(&run.model, &SOURCES);
    // Metal caches a weight's buffer by its address, so a backend serves one
    // load: a second could be given the first one's freed memory.
    let device = || {
        let metal = larql_compute_metal::MetalBackend::new().expect("a Metal device");
        DevicePlanBackend::new(metal, "metal-shared-kv", WeightFormat::F32)
    };
    assert_ways_match(&run, &device(), &device(), &want);
}

fn assert_runs_on<B: PlanBackend>(run: &Encoded<SharedMiniature>, backend: &B, want: &[f32]) {
    assert_ways_match(run, backend, backend, want);
}

pub(super) fn assert_ways_match<B: PlanBackend>(
    run: &Encoded<SharedMiniature>,
    backend: &B,
    stepping: &B,
    want: &[f32],
) {
    let batch = run.batch(backend, &SHARED_TOKENS);
    let mut session = run.session(stepping);
    let mut stepped = Vec::new();
    for &token in &SHARED_TOKENS {
        stepped = session.step(token).unwrap().logits.unwrap();
    }
    for (way, got) in [("batch", batch), ("decode", stepped)] {
        let drift = max_abs_diff(want, &got);
        assert!(
            drift < PARITY_TOLERANCE,
            "{} {way} drifts by {drift}",
            backend.name()
        );
    }
}

/// A backend with no such kernel says so. It never falls back to the
/// ordinary one, which would ask for K and V weights.
#[test]
fn a_backend_without_the_kernel_refuses_by_name() {
    let run = run(SharedForm::default());
    let backend = NoDownInputBackend(ReferenceBackend);
    let mut session = run.session(&backend);
    let refused = session.step(SHARED_TOKENS[0]).err().unwrap().to_string();
    assert!(
        refused.contains("not served by the no-down-input backend"),
        "{refused}"
    );
}
