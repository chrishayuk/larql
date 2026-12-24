//! f64 arithmetic for the independent forwards, sharing nothing with the
//! executors.

pub(super) type Rows = Vec<Vec<f64>>;

pub(super) fn layer_norm(x: &[f64], w: &[f32], b: &[f32], eps: f64) -> Vec<f64> {
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
    let inv = 1.0 / (var + eps).sqrt();
    x.iter()
        .zip(w.iter().zip(b))
        .map(|(v, (w, b))| (v - mean) * inv * f64::from(*w) + f64::from(*b))
        .collect()
}

/// A projection whose weight at (output `o`, input `i`) is `at(o, i)`.
pub(super) fn project(x: &[f64], b: &[f32], at: impl Fn(usize, usize) -> f32) -> Vec<f64> {
    b.iter()
        .enumerate()
        .map(|(o, b)| {
            f64::from(*b)
                + x.iter()
                    .enumerate()
                    .map(|(i, v)| v * f64::from(at(o, i)))
                    .sum::<f64>()
        })
        .collect()
}

/// `nn.Linear`: the weight is `[out, in]`.
pub(super) fn linear(x: &[f64], w: &[f32], b: &[f32]) -> Vec<f64> {
    project(x, b, |o, i| w[o * x.len() + i])
}

/// `Conv1D`: the weight is `[in, out]`.
pub(super) fn conv1d(x: &[f64], w: &[f32], b: &[f32]) -> Vec<f64> {
    project(x, b, |o, i| w[i * b.len() + o])
}

pub(super) fn gelu_tanh(x: f64) -> f64 {
    0.5 * x * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x * x * x)).tanh())
}

pub(super) fn gelu_exact(x: f64) -> f64 {
    0.5 * x * (1.0 + erf(x / std::f64::consts::SQRT_2))
}

/// erf by `2/sqrt(pi) e^(-x^2) sum 2^n x^(2n+1) / (2n+1)!!`, whose terms
/// share one sign: the alternating Maclaurin series cancels away every
/// digit well before erf saturates.
fn erf(x: f64) -> f64 {
    const SATURATED: f64 = 6.0;
    if x.abs() > SATURATED {
        return x.signum();
    }
    let (mut term, mut sum, mut odd) = (x, x, 1.0);
    while term.abs() > f64::EPSILON * sum.abs() {
        odd += 2.0;
        term *= 2.0 * x * x / odd;
        sum += term;
    }
    sum * (-x * x).exp() * std::f64::consts::FRAC_2_SQRT_PI
}

/// Causal softmax attention over `[position][head * head_dim + d]` rows,
/// scores divided by `sqrt(head_dim)`.
pub(super) fn attend(q: &Rows, k: &Rows, v: &Rows, head_dim: usize) -> Rows {
    attend_biased(q, k, v, head_dim, |_, _, _| 0.0)
}

/// [`attend`] with `bias(head, query_position, key_position)` added to each
/// divided score.
pub(super) fn attend_biased(
    q: &Rows,
    k: &Rows,
    v: &Rows,
    head_dim: usize,
    bias: impl Fn(usize, usize, usize) -> f64,
) -> Rows {
    let width = q[0].len();
    let mut out = vec![vec![0.0; width]; q.len()];
    for (p, row) in out.iter_mut().enumerate() {
        for at in (0..width).step_by(head_dim) {
            let head = at..at + head_dim;
            let scores: Vec<f64> = (0..=p)
                .map(|j| {
                    let dot: f64 = head.clone().map(|d| q[p][d] * k[j][d]).sum();
                    dot / (head_dim as f64).sqrt() + bias(at / head_dim, p, j)
                })
                .collect();
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let total: f64 = scores.iter().map(|s| (s - max).exp()).sum();
            for (j, score) in scores.iter().enumerate() {
                for d in head.clone() {
                    row[d] += (score - max).exp() / total * v[j][d];
                }
            }
        }
    }
    out
}

/// `apply_rotary_pos_emb` on the leading `rotated` dimensions of each
/// head: dimension `f` pairs with `f + rotated / 2`.
pub(super) fn rotate(rows: &mut Rows, head_dim: usize, rotated: usize, base: f64) {
    let half = rotated / 2;
    for (p, row) in rows.iter_mut().enumerate() {
        for head in row.chunks_mut(head_dim) {
            for f in 0..half {
                let angle = p as f64 * base.powf(-2.0 * f as f64 / rotated as f64);
                let (a, b) = (head[f], head[f + half]);
                head[f] = a * angle.cos() - b * angle.sin();
                head[f + half] = b * angle.cos() + a * angle.sin();
            }
        }
    }
}

/// GPT-J's `rotate_every_two` on the leading `rotated` dimensions of each
/// head: dimension `2f` pairs with `2f + 1`, at frequencies over `basis`.
pub(super) fn rotate_adjacent(
    rows: &mut Rows,
    head_dim: usize,
    rotated: usize,
    basis: usize,
    base: f64,
) {
    for (p, row) in rows.iter_mut().enumerate() {
        for head in row.chunks_mut(head_dim) {
            for f in 0..rotated / 2 {
                let angle = p as f64 / base.powf(2.0 * f as f64 / basis as f64);
                let (a, b) = (head[2 * f], head[2 * f + 1]);
                head[2 * f] = a * angle.cos() - b * angle.sin();
                head[2 * f + 1] = b * angle.cos() + a * angle.sin();
            }
        }
    }
}

pub(super) fn add(x: &mut [f64], delta: &[f64]) {
    x.iter_mut().zip(delta).for_each(|(x, d)| *x += d);
}

/// The head: one logit per row of `table`.
pub(super) fn unembed(x: &[f64], table: &[f32]) -> Vec<f32> {
    table
        .chunks(x.len())
        .map(|row| {
            x.iter()
                .zip(row)
                .map(|(x, w)| x * f64::from(*w))
                .sum::<f64>() as f32
        })
        .collect()
}
