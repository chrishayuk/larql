//! Dense tensors of three element types. Every sum runs in ascending index
//! order and accumulates in the type of its inputs.

use std::sync::Arc;

use crate::error::{refused, step, Result};
use crate::ir::{DType, Func, Keep, Op, Red, Ties};

#[derive(Clone, Debug, PartialEq)]
pub enum Data {
    F64(Vec<f64>),
    F32(Vec<f32>),
    I64(Vec<i64>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Data,
}

pub type Value = Arc<Tensor>;

pub fn size(shape: &[usize]) -> usize {
    shape.iter().product()
}

/// Evaluate the same expression for whichever real type `$t` holds, and wrap
/// the vector it gives back in that type.
macro_rules! per_real {
    ($t:expr, $v:ident => $body:expr) => {
        match &$t.data {
            Data::F64($v) => Data::F64($body),
            Data::F32($v) => Data::F32($body),
            Data::I64(_) => return step("an integer where a real is needed"),
        }
    };
}

/// The arithmetic both real types share.
trait Real: Copy + PartialOrd {
    const ZERO: Self;
    const ONE: Self;
    const LOWEST: Self;
    fn add(self, o: Self) -> Self;
    fn sub(self, o: Self) -> Self;
    fn mul(self, o: Self) -> Self;
    fn div(self, o: Self) -> Self;
    fn max(self, o: Self) -> Self;
    fn min(self, o: Self) -> Self;
    fn exp(self) -> Self;
    fn ln(self) -> Self;
    fn sqrt(self) -> Self;
    fn tanh(self) -> Self;
    fn sin(self) -> Self;
    fn cos(self) -> Self;
    fn pow(self, o: Self) -> Self;
    fn neg(self) -> Self;
    fn finite(self) -> bool;
    fn above_twenty(self) -> bool;
}

macro_rules! real {
    ($t:ident) => {
        impl Real for $t {
            const ZERO: Self = 0.0;
            const ONE: Self = 1.0;
            const LOWEST: Self = $t::NEG_INFINITY;
            fn add(self, o: Self) -> Self {
                self + o
            }
            fn sub(self, o: Self) -> Self {
                self - o
            }
            fn mul(self, o: Self) -> Self {
                self * o
            }
            fn div(self, o: Self) -> Self {
                self / o
            }
            fn max(self, o: Self) -> Self {
                $t::max(self, o)
            }
            fn min(self, o: Self) -> Self {
                $t::min(self, o)
            }
            fn exp(self) -> Self {
                $t::exp(self)
            }
            fn ln(self) -> Self {
                $t::ln(self)
            }
            fn sqrt(self) -> Self {
                $t::sqrt(self)
            }
            fn tanh(self) -> Self {
                $t::tanh(self)
            }
            fn sin(self) -> Self {
                $t::sin(self)
            }
            fn cos(self) -> Self {
                $t::cos(self)
            }
            fn pow(self, o: Self) -> Self {
                $t::powf(self, o)
            }
            fn neg(self) -> Self {
                -self
            }
            fn finite(self) -> bool {
                self.is_finite()
            }
            fn above_twenty(self) -> bool {
                self > 20.0
            }
        }
    };
}
real!(f64);
real!(f32);

impl Tensor {
    /// A tensor whose data fills its shape, or a refusal.
    pub fn new(shape: Vec<usize>, data: Data) -> Result<Self> {
        let want = shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d));
        let t = Self { shape, data };
        if want != Some(t.len()) {
            return refused(format!("{} elements do not fill {:?}", t.len(), t.shape));
        }
        Ok(t)
    }
    pub fn f64s(shape: &[usize], data: Vec<f64>) -> Result<Self> {
        Self::new(shape.to_vec(), Data::F64(data))
    }
    pub fn f32s(shape: &[usize], data: Vec<f32>) -> Result<Self> {
        Self::new(shape.to_vec(), Data::F32(data))
    }
    pub fn i64s(shape: &[usize], data: Vec<i64>) -> Result<Self> {
        Self::new(shape.to_vec(), Data::I64(data))
    }
    pub fn len(&self) -> usize {
        match &self.data {
            Data::F64(v) => v.len(),
            Data::F32(v) => v.len(),
            Data::I64(v) => v.len(),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn dtype(&self) -> DType {
        match self.data {
            Data::F64(_) => DType::F64,
            Data::F32(_) => DType::F32,
            Data::I64(_) => DType::I64,
        }
    }
    pub fn as_f64(&self) -> Result<&[f64]> {
        match &self.data {
            Data::F64(v) => Ok(v),
            _ => step(format!("{:?} where F64 is needed", self.dtype())),
        }
    }
    pub fn as_f32(&self) -> Result<&[f32]> {
        match &self.data {
            Data::F32(v) => Ok(v),
            _ => step(format!("{:?} where F32 is needed", self.dtype())),
        }
    }
    pub fn as_i64(&self) -> Result<&[i64]> {
        match &self.data {
            Data::I64(v) => Ok(v),
            _ => step(format!("{:?} where I64 is needed", self.dtype())),
        }
    }
    /// The only element of an integer tensor.
    pub fn integer(&self) -> Result<i64> {
        match self.as_i64()? {
            [x] => Ok(*x),
            _ => step("not a single integer"),
        }
    }
    /// Equal in type, shape and every bit. Unlike `==`, this tells -0 from 0
    /// and a NaN from another.
    pub fn same_bits(&self, o: &Self) -> bool {
        fn all<T: Copy, B: PartialEq>(x: &[T], y: &[T], bits: fn(T) -> B) -> bool {
            x.len() == y.len() && x.iter().zip(y).all(|(p, q)| bits(*p) == bits(*q))
        }
        self.shape == o.shape
            && match (&self.data, &o.data) {
                (Data::F64(x), Data::F64(y)) => all(x, y, f64::to_bits),
                (Data::F32(x), Data::F32(y)) => all(x, y, f32::to_bits),
                (Data::I64(x), Data::I64(y)) => x == y,
                _ => false,
            }
    }
}

fn strides(shape: &[usize]) -> Vec<usize> {
    let mut out = vec![1; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        out[i] = out[i + 1] * shape[i + 1];
    }
    out
}

pub fn constant(dtype: DType, value: &str) -> Result<Tensor> {
    fn read<T: std::str::FromStr>(value: &str) -> Result<Vec<T>> {
        match value.parse() {
            Ok(x) => Ok(vec![x]),
            Err(_) => refused(format!("{value:?} is not a number of this type")),
        }
    }
    let data = match dtype {
        DType::F64 => Data::F64(read(value)?),
        DType::F32 => Data::F32(read(value)?),
        DType::I64 => Data::I64(read(value)?),
    };
    Tensor::new(vec![], data)
}

pub fn take(table: &Tensor, index: &Tensor, axis: usize) -> Result<Tensor> {
    let ids = index.as_i64()?;
    let Some(&n) = table.shape.get(axis) else {
        return step(format!("axis {axis} of a rank {} table", table.shape.len()));
    };
    let mut rows = Vec::with_capacity(ids.len());
    for &i in ids {
        match usize::try_from(i) {
            Ok(i) if i < n => rows.push(i),
            _ => return step(format!("index {i} outside 0..{n}")),
        }
    }
    let outer = size(&table.shape[..axis]);
    let inner = size(&table.shape[axis + 1..]);
    fn gather<T: Copy>(d: &[T], outer: usize, n: usize, inner: usize, rows: &[usize]) -> Vec<T> {
        let mut out = Vec::with_capacity(outer * rows.len() * inner);
        for block in 0..outer {
            for &i in rows {
                let start = (block * n + i) * inner;
                out.extend_from_slice(&d[start..start + inner]);
            }
        }
        out
    }
    let mut shape = table.shape[..axis].to_vec();
    shape.extend(&index.shape);
    shape.extend(&table.shape[axis + 1..]);
    let data = match &table.data {
        Data::F64(d) => Data::F64(gather(d, outer, n, inner, &rows)),
        Data::F32(d) => Data::F32(gather(d, outer, n, inner, &rows)),
        Data::I64(d) => Data::I64(gather(d, outer, n, inner, &rows)),
    };
    Tensor::new(shape, data)
}

pub fn slice(t: &Tensor, axis: usize, from: usize, to: usize) -> Result<Tensor> {
    if from > to || t.shape.get(axis).is_none_or(|&n| to > n) {
        return step("slice outside the axis");
    }
    let index = Tensor::i64s(&[to - from], (from as i64..to as i64).collect())?;
    take(t, &index, axis)
}

/// The letters of `ab,bc->ac`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spec {
    pub inputs: [Vec<char>; 2],
    pub output: Vec<char>,
}

pub fn parse_spec(spec: &str) -> Result<Spec> {
    let letters = |s: &str| -> Result<Vec<char>> {
        let v: Vec<char> = s.chars().collect();
        if v.iter().any(|c| !c.is_ascii_lowercase()) {
            return refused(format!("{spec}: axes are named by lower-case letters"));
        }
        match v.iter().enumerate().find(|(i, c)| v[..*i].contains(c)) {
            Some((_, c)) => refused(format!("{spec}: {c} repeats")),
            None => Ok(v),
        }
    };
    let split = spec
        .split_once("->")
        .and_then(|(l, r)| l.split_once(',').map(|(x, y)| (x, y, r)));
    let Some((x, y, out)) = split else {
        return refused(format!("{spec}: two inputs and an output are needed"));
    };
    let inputs = [letters(x)?, letters(y)?];
    let output = letters(out)?;
    if let Some(c) = output
        .iter()
        .find(|c| !inputs.iter().any(|v| v.contains(c)))
    {
        return refused(format!("{spec}: {c} only in the output"));
    }
    Ok(Spec { inputs, output })
}

/// The loop of a contraction: extents and strides, output letters first and
/// in order, then the summed ones in order of first appearance.
struct Loop {
    dims: Vec<usize>,
    steps: [Vec<usize>; 3],
    shape: Vec<usize>,
}

fn contraction(x: &[usize], y: &[usize], spec: &Spec) -> Result<Loop> {
    let mut extents: Vec<(char, usize)> = Vec::new();
    for (letters, shape) in spec.inputs.iter().zip([x, y]) {
        if letters.len() != shape.len() {
            return step(format!("contract: a rank {} input", shape.len()));
        }
        for (&c, &n) in letters.iter().zip(shape) {
            match extents.iter().find(|e| e.0 == c) {
                Some(e) if e.1 != n => {
                    return step(format!("contract: {c} is {} and {n}", e.1));
                }
                Some(_) => {}
                None => extents.push((c, n)),
            }
        }
    }
    let extent = |c: char| extents.iter().find(|e| e.0 == c).map_or(0, |e| e.1);
    let mut order = spec.output.clone();
    order.extend(
        extents
            .iter()
            .map(|e| e.0)
            .filter(|c| !spec.output.contains(c)),
    );
    let along = |letters: &[char], shape: &[usize]| -> Vec<usize> {
        let own = strides(shape);
        order
            .iter()
            .map(|c| letters.iter().position(|d| d == c).map_or(0, |i| own[i]))
            .collect()
    };
    let shape: Vec<usize> = spec.output.iter().map(|&c| extent(c)).collect();
    Ok(Loop {
        dims: order.iter().map(|&c| extent(c)).collect(),
        steps: [
            along(&spec.inputs[0], x),
            along(&spec.inputs[1], y),
            along(&spec.output, &shape),
        ],
        shape,
    })
}

/// Multiplications a contraction makes, for the budget.
pub fn contract_work(x: &[usize], y: &[usize], spec: &str) -> Result<usize> {
    let plan = contraction(x, y, &parse_spec(spec)?)?;
    Ok(plan.dims.iter().fold(1usize, |n, &d| n.saturating_mul(d)))
}

fn contract_loop<T: Real>(x: &[T], y: &[T], plan: &Loop) -> Vec<T> {
    let mut out = vec![T::ZERO; size(&plan.shape)];
    if plan.dims.contains(&0) {
        return out;
    }
    // the innermost index runs in a plain loop; the rest is an odometer
    let rank = plan.dims.len();
    let (inner, outer) = match rank {
        0 => (1, 0),
        _ => (plan.dims[rank - 1], rank - 1),
    };
    let by = |k: usize| {
        if rank == 0 {
            0
        } else {
            plan.steps[k][rank - 1]
        }
    };
    let (sx, sy, so) = (by(0), by(1), by(2));
    let mut at = vec![0usize; outer];
    loop {
        let start = |k: usize| {
            at.iter()
                .zip(&plan.steps[k])
                .map(|(i, s)| i * s)
                .sum::<usize>()
        };
        let (px, py, po) = (start(0), start(1), start(2));
        for i in 0..inner {
            let o = &mut out[po + i * so];
            *o = o.add(x[px + i * sx].mul(y[py + i * sy]));
        }
        let mut k = outer;
        loop {
            if k == 0 {
                return out;
            }
            k -= 1;
            at[k] += 1;
            if at[k] < plan.dims[k] {
                break;
            }
            at[k] = 0;
        }
    }
}

/// A row vector times a matrix, row by row: the same additions in the same
/// order as the general loop, without its stride through memory.
fn row_times_matrix<T: Real>(x: &[T], m: &[T], columns: usize) -> Vec<T> {
    let mut out = vec![T::ZERO; columns];
    if columns == 0 {
        return out;
    }
    for (&u, row) in x.iter().zip(m.chunks_exact(columns)) {
        for (o, &v) in out.iter_mut().zip(row) {
            *o = o.add(u.mul(v));
        }
    }
    out
}

pub fn contract(x: &Tensor, y: &Tensor, spec: &str) -> Result<Tensor> {
    let plan = contraction(&x.shape, &y.shape, &parse_spec(spec)?)?;
    let fast = spec == "i,ij->j";
    fn run<T: Real>(x: &[T], y: &[T], plan: &Loop, fast: bool) -> Vec<T> {
        if fast {
            return row_times_matrix(x, y, plan.shape[0]);
        }
        contract_loop(x, y, plan)
    }
    let data = match (&x.data, &y.data) {
        (Data::F64(p), Data::F64(q)) => Data::F64(run(p, q, &plan, fast)),
        (Data::F32(p), Data::F32(q)) => Data::F32(run(p, q, &plan, fast)),
        _ => return step("contract needs two inputs of one real type"),
    };
    Tensor::new(plan.shape, data)
}

/// Trailing-axis broadcasting; an extent of 1 stretches.
pub fn broadcast(x: &[usize], y: &[usize]) -> Result<Vec<usize>> {
    let rank = x.len().max(y.len());
    let extent = |s: &[usize], i: usize| (i + s.len()).checked_sub(rank).map_or(1, |k| s[k]);
    (0..rank)
        .map(|i| match (extent(x, i), extent(y, i)) {
            (p, q) if p == q => Ok(p),
            (1, q) => Ok(q),
            (p, 1) => Ok(p),
            _ => step(format!("shapes {x:?} and {y:?} do not align")),
        })
        .collect()
}

fn pairs<T: Copy, U>(
    (x, xs): (&[T], &[usize]),
    (y, ys): (&[T], &[usize]),
    shape: &[usize],
    f: impl Fn(T, T) -> U,
) -> Vec<U> {
    let whole = strides(shape);
    let index = |s: &[usize], own: &[usize], k: usize| -> usize {
        if s == shape {
            return k;
        }
        let skip = shape.len() - s.len();
        (0..s.len())
            .filter(|&i| s[i] != 1)
            .map(|i| (k / whole[i + skip]) % s[i] * own[i])
            .sum()
    };
    let (ox, oy) = (strides(xs), strides(ys));
    (0..size(shape))
        .map(|k| f(x[index(xs, &ox, k)], y[index(ys, &oy, k)]))
        .collect()
}

fn real_operator<T: Real>(op: &Op) -> Option<fn(T, T) -> T> {
    Some(match op {
        Op::Add {} => T::add,
        Op::Sub {} => T::sub,
        Op::Mul {} => T::mul,
        Op::Div {} => T::div,
        Op::Max {} => T::max,
        Op::Min {} => T::min,
        Op::Pow {} => T::pow,
        _ => return None,
    })
}

pub fn arithmetic(x: &Tensor, y: &Tensor, op: &Op) -> Result<Tensor> {
    let shape = broadcast(&x.shape, &y.shape)?;
    let undefined = || crate::ProgramError::Step(format!("{} is not defined here", op.name()));
    let data = match (&x.data, &y.data) {
        (Data::F64(p), Data::F64(q)) => {
            let f = real_operator(op).ok_or_else(undefined)?;
            Data::F64(pairs((p, &x.shape), (q, &y.shape), &shape, f))
        }
        (Data::F32(p), Data::F32(q)) => {
            let f = real_operator(op).ok_or_else(undefined)?;
            Data::F32(pairs((p, &x.shape), (q, &y.shape), &shape, f))
        }
        (Data::I64(p), Data::I64(q)) => {
            let f: fn(i64, i64) -> Option<i64> = match op {
                Op::Add {} => i64::checked_add,
                Op::Sub {} => i64::checked_sub,
                Op::Mul {} => i64::checked_mul,
                _ => return Err(undefined()),
            };
            let out: Option<Vec<i64>> = pairs((p, &x.shape), (q, &y.shape), &shape, f)
                .into_iter()
                .collect();
            match out {
                Some(v) => Data::I64(v),
                None => return step("integer overflow"),
            }
        }
        _ => return step("mixed types: a conversion must be written as a cast"),
    };
    let out = Tensor::new(shape, data)?;
    if matches!(op, Op::Pow {}) {
        all_finite(&out, "pow")?;
    }
    Ok(out)
}

/// Refuses a real result with a value that is not finite.
fn all_finite(t: &Tensor, what: &str) -> Result<()> {
    let ok = match &t.data {
        Data::F64(v) => v.iter().all(|x| x.is_finite()),
        Data::F32(v) => v.iter().all(|x| x.is_finite()),
        Data::I64(_) => true,
    };
    if ok {
        return Ok(());
    }
    step(format!("{what} gave a value that is not finite"))
}

pub fn map(t: &Tensor, func: Func) -> Result<Tensor> {
    fn each<T: Real>(v: &[T], func: Func) -> Vec<T> {
        let f: fn(T) -> T = match func {
            Func::Neg => T::neg,
            Func::Exp => T::exp,
            Func::Log => T::ln,
            Func::Square => |x| x.mul(x),
            Func::Sqrt => T::sqrt,
            Func::Tanh => T::tanh,
            Func::Sin => T::sin,
            Func::Cos => T::cos,
            Func::Softplus => |x| {
                if x.above_twenty() {
                    x
                } else {
                    T::ONE.add(x.exp()).ln()
                }
            },
        };
        v.iter().map(|&x| f(x)).collect()
    }
    let data = per_real!(t, v => each(v, func));
    let out = Tensor::new(t.shape.clone(), data)?;
    if matches!(func, Func::Sin | Func::Cos) {
        all_finite(&out, &format!("map.{func:?}").to_lowercase())?;
    }
    Ok(out)
}

pub fn reduce(t: &Tensor, func: Red, keep: bool) -> Result<Tensor> {
    let Some((&n, outer)) = t.shape.split_last() else {
        return step("a scalar has no axis");
    };
    fn rows<T: Real>(v: &[T], n: usize, rows: usize, func: Red) -> Vec<T> {
        (0..rows)
            .map(|i| {
                let row = v[i * n..(i + 1) * n].iter();
                match func {
                    Red::Sum => row.fold(T::ZERO, |s, &x| s.add(x)),
                    Red::Max => row.fold(T::LOWEST, |s, &x| s.max(x)),
                }
            })
            .collect()
    }
    let count = size(outer);
    let data = per_real!(t, v => rows(v, n, count, func));
    let mut shape = outer.to_vec();
    if keep {
        shape.push(1);
    }
    Tensor::new(shape, data)
}

pub fn bucket(t: &Tensor, edges: &[i64]) -> Result<Tensor> {
    let below = |x: &i64| edges.iter().filter(|e| x > e).count() as i64;
    let out = t.as_i64()?.iter().map(below).collect();
    Tensor::i64s(&t.shape, out)
}

pub fn select(t: &Tensor, count: Option<usize>, keep: Keep, ties: Ties) -> Result<Tensor> {
    if t.shape.len() != 1 {
        return step("select needs a vector of scores");
    }
    fn chosen<T: Real>(v: &[T], count: Option<usize>, keep: Keep, ties: Ties) -> Vec<i64> {
        let kept = |x: T| x.finite() && (keep == Keep::Finite || x > T::ZERO);
        let mut ids: Vec<usize> = (0..v.len()).filter(|&i| kept(v[i])).collect();
        ids.sort_by(|&a, &b| {
            let by_index = match ties {
                Ties::LowestIndex => a.cmp(&b),
                Ties::HighestIndex => b.cmp(&a),
            };
            // only finite scores are here, so they always compare
            v[b].partial_cmp(&v[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(by_index)
        });
        ids.truncate(count.unwrap_or(usize::MAX));
        ids.into_iter().map(|i| i as i64).collect()
    }
    let ids = match &t.data {
        Data::F64(v) => chosen(v, count, keep, ties),
        Data::F32(v) => chosen(v, count, keep, ties),
        Data::I64(_) => return step("select needs real scores"),
    };
    Tensor::i64s(&[ids.len()], ids)
}

pub fn concat(inputs: &[Value]) -> Result<Tensor> {
    let Some(first) = inputs.first().filter(|t| !t.shape.is_empty()) else {
        return step("concat needs inputs with an axis");
    };
    let mut out = (**first).clone();
    for t in &inputs[1..] {
        if t.shape.is_empty() || t.shape[1..] != out.shape[1..] {
            return step("shapes differ beyond the first axis");
        }
        append(&mut out, t)?;
        out.shape[0] += t.shape[0];
    }
    Ok(out)
}

/// Add the elements of `row` at the end of `to`. The caller fixes the shape.
pub(crate) fn append(to: &mut Tensor, row: &Tensor) -> Result<()> {
    match (&mut to.data, &row.data) {
        (Data::F64(x), Data::F64(y)) => x.extend_from_slice(y),
        (Data::F32(x), Data::F32(y)) => x.extend_from_slice(y),
        (Data::I64(x), Data::I64(y)) => x.extend_from_slice(y),
        _ => return step("mixed types: a conversion must be written as a cast"),
    }
    Ok(())
}

/// Rows `at` of `to` replaced by the rows of `values`, in order.
/// The bits of row `k`, for telling whether a write changed it.
pub(crate) fn row_bits(t: &Tensor, k: usize) -> Vec<u64> {
    let width = t.len() / t.shape[0].max(1);
    let span = k * width..(k + 1) * width;
    match &t.data {
        Data::F64(x) => x[span].iter().map(|v| v.to_bits()).collect(),
        Data::F32(x) => x[span].iter().map(|v| u64::from(v.to_bits())).collect(),
        Data::I64(x) => x[span].iter().map(|v| *v as u64).collect(),
    }
}

pub(crate) fn write_rows(to: &mut Tensor, at: &[usize], values: &Tensor) -> Result<()> {
    let width = to.len() / to.shape[0].max(1);
    fn put<T: Copy>(x: &mut [T], y: &[T], at: &[usize], width: usize) {
        for (i, &k) in at.iter().enumerate() {
            x[k * width..(k + 1) * width].copy_from_slice(&y[i * width..(i + 1) * width]);
        }
    }
    match (&mut to.data, &values.data) {
        (Data::F64(x), Data::F64(y)) => put(x, y, at, width),
        (Data::F32(x), Data::F32(y)) => put(x, y, at, width),
        (Data::I64(x), Data::I64(y)) => put(x, y, at, width),
        _ => return step("mixed types: a conversion must be written as a cast"),
    }
    Ok(())
}

pub fn group(values: &Tensor, keys: &Tensor, func: Red, size: usize) -> Result<Tensor> {
    let keys = keys.as_i64()?;
    if values.len() != keys.len() {
        return step("as many keys as values are needed");
    }
    let mut cells = Vec::with_capacity(keys.len());
    for &k in keys {
        match usize::try_from(k) {
            Ok(k) if k < size => cells.push(k),
            _ => return step(format!("key {k} outside 0..{size}")),
        }
    }
    fn gather<T: Real>(v: &[T], cells: &[usize], func: Red, size: usize) -> Vec<T> {
        let start = match func {
            Red::Sum => T::ZERO,
            Red::Max => T::LOWEST,
        };
        let mut out = vec![start; size];
        for (&x, &c) in v.iter().zip(cells) {
            out[c] = match func {
                Red::Sum => out[c].add(x),
                Red::Max => out[c].max(x),
            };
        }
        out
    }
    let data = per_real!(values, v => gather(v, &cells, func, size));
    Tensor::new(vec![size], data)
}

/// To a real type, rounding to nearest, ties to even (Rust's `as`). An integer
/// past 2^53 may therefore change; a real never becomes an integer.
pub fn cast(t: &Tensor, to: DType) -> Result<Tensor> {
    let data = match (&t.data, to) {
        (Data::I64(v), DType::I64) => Data::I64(v.clone()),
        (Data::I64(v), DType::F64) => Data::F64(v.iter().map(|&x| x as f64).collect()),
        (Data::I64(v), DType::F32) => Data::F32(v.iter().map(|&x| x as f32).collect()),
        (Data::F64(v), DType::F64) => Data::F64(v.clone()),
        (Data::F64(v), DType::F32) => Data::F32(v.iter().map(|&x| x as f32).collect()),
        (Data::F32(v), DType::F32) => Data::F32(v.clone()),
        (Data::F32(v), DType::F64) => Data::F64(v.iter().map(|&x| f64::from(x)).collect()),
        (_, DType::I64) => return step("a real cannot become an integer"),
    };
    Tensor::new(t.shape.clone(), data)
}
