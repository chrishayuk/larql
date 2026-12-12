//! Choosing a token without leaving f64.
//!
//! Separate from [`Sampler`](crate::layer_graph::generate::sampling::Sampler),
//! which works in f32 throughout and whose results must not move. Only the
//! two rules the experiment needs are here; there is no field for the others,
//! so asking for one cannot be ignored.

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::{refuse, ProgramSession, Scores};
use crate::error::InferenceError;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Rule {
    /// The highest score; of equal scores, the lowest id. (The f32 sampler
    /// takes the highest id.)
    Greedy,
    /// Draw from `softmax(scores / temperature)`.
    Sample { temperature: f64, seed: u64 },
}

pub struct Choose {
    rule: Rule,
    rng: StdRng,
}

impl Choose {
    pub fn new(rule: Rule) -> Result<Self, InferenceError> {
        let seed = match rule {
            Rule::Greedy => 0,
            Rule::Sample { temperature, seed } => {
                if !(temperature > 0.0 && temperature.is_finite()) {
                    return Err(refuse(format!("temperature {temperature} is not positive")));
                }
                seed
            }
        };
        Ok(Self {
            rule,
            rng: StdRng::seed_from_u64(seed),
        })
    }

    /// An id, from scores of either type. f32 widens to f64 exactly. Minus
    /// infinity is an id that cannot be chosen; NaN and plus infinity are
    /// refused.
    pub fn pick(&mut self, scores: &Scores) -> Result<u32, InferenceError> {
        match scores {
            Scores::F64(v) => self.pick_f64(v),
            Scores::F32(v) => {
                let wide: Vec<f64> = v.iter().map(|&x| f64::from(x)).collect();
                self.pick_f64(&wide)
            }
        }
    }

    fn pick_f64(&mut self, scores: &[f64]) -> Result<u32, InferenceError> {
        if scores.iter().any(|s| s.is_nan() || *s == f64::INFINITY) {
            return Err(refuse("a score is NaN or plus infinity"));
        }
        let mut best = None;
        for (i, &s) in scores.iter().enumerate() {
            if s > best.map_or(f64::NEG_INFINITY, |(_, b)| b) {
                best = Some((i, s));
            }
        }
        let Some((at, top)) = best else {
            return Err(refuse("no id can be chosen"));
        };
        let id = match self.rule {
            Rule::Greedy => at,
            Rule::Sample { temperature, .. } => {
                let weight = |s: f64| ((s - top) / temperature).exp();
                let total: f64 = scores.iter().map(|&s| weight(s)).sum();
                draw(
                    scores.iter().map(|&s| weight(s)),
                    self.rng.gen::<f64>() * total,
                )
                .unwrap_or(at)
            }
        };
        u32::try_from(id).map_err(|_| refuse("an id past u32"))
    }
}

/// The first id whose running total passes `point`, which is below the whole.
fn draw(weights: impl Iterator<Item = f64>, point: f64) -> Option<usize> {
    let mut running = 0.0;
    weights.enumerate().find_map(|(i, w)| {
        running += w;
        (w > 0.0 && running > point).then_some(i)
    })
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Generated {
    /// The end token is not included.
    pub tokens: Vec<u32>,
    pub ended: bool,
}

/// Up to `most` tokens after `prompt`. An empty prompt needs a program that
/// predicts before any token, and a session that has consumed none.
pub fn generate(
    session: &mut ProgramSession<'_>,
    prompt: &[u32],
    most: usize,
    end: Option<u32>,
    choose: &mut Choose,
) -> Result<Generated, InferenceError> {
    let mut scores = match (prompt, session.before_any_token()) {
        ([], Some(first)) if session.position() == 0 => first.clone(),
        ([], _) => return Err(refuse("nothing to continue from: give a prompt")),
        _ => session.prefill(prompt)?,
    };
    let mut tokens = Vec::new();
    while tokens.len() < most {
        let id = choose.pick(&scores)?;
        if Some(id) == end {
            return Ok(Generated {
                tokens,
                ended: true,
            });
        }
        tokens.push(id);
        if tokens.len() < most {
            scores = session.step(id)?;
        }
    }
    Ok(Generated {
        tokens,
        ended: false,
    })
}
