//! A value computed from the same run at the same position: what a route
//! puts at an input or write point (see [`super::intervene_points`]).
//!
//! The atoms are points that have already executed, zero, a vector the
//! caller supplies for the position, and the layer's own FFN branch
//! applied to a value. With sums and scalar
//! multiples, these are enough to write a sublayer's write in terms of
//! its parts. For an FFN reading `x + a`:
//!
//! ```text
//! I(x, a) = F(x + a) − F(x) − F(a) + F(0)
//! ```
//!
//! The additive reconstruction is `F(x) + F(a) − F(0)`. `Branch { shared }`
//! evaluates the branch with its RMSNorm scale fixed to the scale of the
//! site's actual input, so the norm's own non-additivity can be separated
//! from the MLP's.
//!
//! Arithmetic is plain f32, element by element. The branch is the
//! executor's own: pre-norm, FFN, post-norm and residual scale.

use std::sync::Arc;

use sha2::{Digest, Sha256};

use super::intervene_points::PointAddress;
use super::observe::SublayerSite;
use crate::error::VindexError;

/// A value of the same run at the same position.
#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    /// The zero vector.
    Zero,
    /// A point that has already executed.
    Point(PointAddress),
    /// `c · e`.
    Scale(f32, Box<Expr>),
    /// `e₁ + e₂ + …`.
    Sum(Vec<Expr>),
    /// The addressed layer's FFN branch applied to a value. `shared`: the
    /// pre-norm divides by the RMS of the site's actual input rather than
    /// of the value.
    Branch { arg: Box<Expr>, shared: bool },
    /// The value's orthogonal projection onto the span of an orthonormal
    /// basis: `Σᵢ (bᵢ · v) bᵢ`.
    Project { arg: Box<Expr>, basis: Arc<Basis> },
    /// A vector supplied by the caller for this position, named by the
    /// hash of its bytes: a value from outside the run (another context,
    /// a control).
    Vector(Arc<Vector>),
}

/// A caller's vector, checked finite and named by its sha256.
#[derive(Debug, Clone, PartialEq)]
pub struct Vector {
    values: Vec<f32>,
    sha256: String,
}

impl Vector {
    /// The vector, or why it is not one: empty or not finite.
    pub fn new(values: Vec<f32>, sha256: String) -> Result<Self, VindexError> {
        if values.is_empty() {
            return Err(VindexError::Parse(
                "a vector needs at least one value".into(),
            ));
        }
        if let Some(i) = values.iter().position(|v| !v.is_finite()) {
            return Err(VindexError::Parse(format!(
                "vector value {i} is {}, not finite",
                values[i]
            )));
        }
        Ok(Self { values, sha256 })
    }

    pub fn width(&self) -> usize {
        self.values.len()
    }

    pub fn sha256(&self) -> &str {
        &self.sha256
    }
}

/// Orthonormal directions, `width` wide, named by the hash of their bytes.
#[derive(Debug, Clone, PartialEq)]
pub struct Basis {
    width: usize,
    rows: Vec<Vec<f32>>,
    sha256: String,
}

/// How far a basis may be from orthonormal: every `bᵢ · bⱼ` within this of `δᵢⱼ`.
pub const BASIS_ORTHONORMAL_TOLERANCE: f64 = 1e-4;

impl Basis {
    /// The basis, or why the rows are not one: empty, ragged, or not orthonormal.
    pub fn new(rows: Vec<Vec<f32>>, sha256: String) -> Result<Self, VindexError> {
        let Some(width) = rows.first().map(Vec::len).filter(|&w| w > 0) else {
            return Err(VindexError::Parse(
                "a basis needs at least one non-empty direction".into(),
            ));
        };
        if let Some(i) = rows.iter().position(|r| r.len() != width) {
            return Err(VindexError::Parse(format!(
                "basis direction {i} is {} wide; direction 0 is {width}",
                rows[i].len()
            )));
        }
        for i in 0..rows.len() {
            for j in i..rows.len() {
                let dot: f64 = rows[i]
                    .iter()
                    .zip(&rows[j])
                    .map(|(a, b)| f64::from(*a) * f64::from(*b))
                    .sum();
                let want = if i == j { 1.0 } else { 0.0 };
                if (dot - want).abs() > BASIS_ORTHONORMAL_TOLERANCE {
                    return Err(VindexError::Parse(format!(
                        "the basis is not orthonormal: direction {i} · direction {j} = {dot:.6}, not {want}"
                    )));
                }
            }
        }
        Ok(Self {
            width,
            rows,
            sha256,
        })
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn rank(&self) -> usize {
        self.rows.len()
    }

    pub fn sha256(&self) -> &str {
        &self.sha256
    }

    fn project(&self, v: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f64; v.len()];
        for b in &self.rows {
            let c: f64 = b
                .iter()
                .zip(v)
                .map(|(x, y)| f64::from(*x) * f64::from(*y))
                .sum();
            for (o, x) in out.iter_mut().zip(b) {
                *o += c * f64::from(*x);
            }
        }
        out.into_iter().map(|x| x as f32).collect()
    }
}

/// What evaluating a branch needs from the step: the branch on a value,
/// with or without the shared norm scale.
pub type BranchEval<'a> = dyn FnMut(&[f32], bool) -> Result<Vec<f32>, VindexError> + 'a;

impl Expr {
    /// Every point the value reads.
    pub fn points(&self) -> Vec<PointAddress> {
        let mut out = Vec::new();
        self.collect(&mut out);
        out
    }

    fn collect(&self, out: &mut Vec<PointAddress>) {
        match self {
            Expr::Zero | Expr::Vector(_) => {}
            Expr::Point(p) => out.push(*p),
            Expr::Scale(_, e) => e.collect(out),
            Expr::Sum(terms) => terms.iter().for_each(|t| t.collect(out)),
            Expr::Branch { arg, .. } | Expr::Project { arg, .. } => arg.collect(out),
        }
    }

    /// Whether the value applies the branch anywhere.
    pub fn applies_branch(&self) -> bool {
        match self {
            Expr::Zero | Expr::Point(_) | Expr::Vector(_) => false,
            Expr::Scale(_, e) | Expr::Project { arg: e, .. } => e.applies_branch(),
            Expr::Sum(terms) => terms.iter().any(Expr::applies_branch),
            Expr::Branch { .. } => true,
        }
    }

    /// The value, spelled into a hash: one tag byte per node.
    pub(super) fn hash_into(&self, hasher: &mut Sha256) {
        match self {
            Expr::Zero => hasher.update(*b"z"),
            Expr::Point(p) => {
                hasher.update(*b"p");
                hasher.update((p.layer as u64).to_le_bytes());
                hasher.update([
                    match p.site {
                        SublayerSite::Attention => 0u8,
                        SublayerSite::Ffn => 1u8,
                    },
                    p.point.hash_byte(),
                ]);
            }
            Expr::Scale(c, e) => {
                hasher.update(*b"*");
                hasher.update(c.to_le_bytes());
                e.hash_into(hasher);
            }
            Expr::Sum(terms) => {
                hasher.update(*b"+");
                hasher.update((terms.len() as u64).to_le_bytes());
                terms.iter().for_each(|t| t.hash_into(hasher));
            }
            Expr::Branch { arg, shared } => {
                hasher.update([if *shared { b'S' } else { b'F' }]);
                arg.hash_into(hasher);
            }
            Expr::Project { arg, basis } => {
                hasher.update(*b"P");
                hasher.update(basis.sha256.as_bytes());
                arg.hash_into(hasher);
            }
            Expr::Vector(v) => {
                hasher.update(*b"v");
                hasher.update(v.sha256.as_bytes());
            }
        }
    }

    /// The value at this position, `width` wide.
    pub(super) fn eval(
        &self,
        width: usize,
        point: &dyn Fn(&PointAddress) -> Option<Vec<f32>>,
        branch: &mut BranchEval<'_>,
    ) -> Result<Vec<f32>, VindexError> {
        match self {
            Expr::Zero => Ok(vec![0.0; width]),
            Expr::Point(p) => point(p).ok_or_else(|| {
                VindexError::Parse(format!(
                    "the value reads {}, which has no value at this position; admission should \
                     have refused it",
                    p.label()
                ))
            }),
            Expr::Scale(c, e) => Ok(e
                .eval(width, point, branch)?
                .into_iter()
                .map(|v| c * v)
                .collect()),
            Expr::Sum(terms) => {
                let mut sum = vec![0.0; width];
                for term in terms {
                    for (s, v) in sum.iter_mut().zip(term.eval(width, point, branch)?) {
                        *s += v;
                    }
                }
                Ok(sum)
            }
            Expr::Branch { arg, shared } => {
                let value = arg.eval(width, point, branch)?;
                branch(&value, *shared)
            }
            Expr::Project { arg, basis } => {
                if basis.width != width {
                    return Err(VindexError::Parse(format!(
                        "the basis is {} wide and the value {width}",
                        basis.width
                    )));
                }
                Ok(basis.project(&arg.eval(width, point, branch)?))
            }
            Expr::Vector(v) => {
                if v.width() != width {
                    return Err(VindexError::Parse(format!(
                        "the vector is {} wide and the value {width}",
                        v.width()
                    )));
                }
                Ok(v.values.clone())
            }
        }
    }
}
