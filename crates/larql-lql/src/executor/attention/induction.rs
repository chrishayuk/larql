//! `INDUCTION <prompt> [TOP n]`: on a prompt that ends in a block written twice, how well the model predicts
//! each pass, and how much each head attends from a token of the second copy to the token that followed it the
//! first time.

use super::bound::Bound;
use super::runner::{Keep, RunOutcome, RunSpec};
use crate::ast::Prompt;
use crate::error::LqlError;
use crate::executor::Session;

/// How many heads `INDUCTION` lists unless `TOP` says.
const DEFAULT_HEADS: usize = 10;
/// The shortest block an induction score is defined over: with one token there is no "token after".
const MIN_BLOCK: usize = 2;
/// Below this a probability prints in scientific notation.
const SCIENTIFIC_BELOW: f64 = 0.01;

/// The repeated block a prompt ends in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Repeat {
    /// The block's length, P.
    pub(super) block: usize,
    /// Where the second copy starts, n − P.
    pub(super) second: usize,
    pub(super) len: usize,
}

impl Repeat {
    /// The largest P whose last 2P tokens are one block written twice.
    pub(super) fn find(ids: &[u32]) -> Option<Self> {
        let len = ids.len();
        (MIN_BLOCK..=len / 2).rev().find_map(|block| {
            let second = len - block;
            (ids[second - block..second] == ids[second..]).then_some(Self { block, second, len })
        })
    }

    /// Positions whose next token is in the first copy: `r − P … r − 2`.
    fn first_pass(&self) -> std::ops::Range<usize> {
        self.second - self.block..self.second - 1
    }

    /// Positions whose next token is in the second copy: `r … n − 2`.
    fn second_pass(&self) -> std::ops::Range<usize> {
        self.second..self.len - 1
    }

    /// Where a token of the second copy at `d` finds what followed it the first time.
    fn induction_source(&self, d: usize) -> usize {
        d + 1 - self.block
    }
}

/// The geometric mean of p(actual next token) over `positions`.
fn mean_probability(outcome: &RunOutcome, positions: std::ops::Range<usize>) -> f64 {
    let logs = &outcome.next_logprobs[positions];
    (logs.iter().sum::<f64>() / logs.len() as f64).exp()
}

/// A probability as a reader compares them: two decimals, or `1.5e-06` when smaller than that shows.
pub(super) fn probability(p: f64) -> String {
    if p >= SCIENTIFIC_BELOW {
        return format!("{p:.2}");
    }
    let short = format!("{p:.1e}");
    match short.split_once('e') {
        Some((mantissa, exponent)) => match exponent.parse::<i32>() {
            Ok(e) => format!(
                "{mantissa}e{}{:02}",
                if e < 0 { '-' } else { '+' },
                e.unsigned_abs()
            ),
            Err(_) => short,
        },
        None => short,
    }
}

/// Every head's induction score, highest first; ties keep layer and head order.
pub(super) fn scores(outcome: &RunOutcome, repeat: &Repeat) -> Vec<(usize, usize, f64)> {
    let mut by_head: std::collections::BTreeMap<(usize, usize), (f64, usize)> = Default::default();
    for (&(layer, head, position), weights) in &outcome.heads {
        if repeat.second_pass().contains(&position) {
            let entry = by_head.entry((layer, head)).or_default();
            entry.0 += f64::from(weights.on(repeat.induction_source(position)));
            entry.1 += 1;
        }
    }
    let mut scores: Vec<(usize, usize, f64)> = by_head
        .into_iter()
        .map(|((layer, head), (sum, n))| (layer, head, sum / n as f64))
        .collect();
    scores.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
    scores
}

impl Session {
    pub(crate) fn exec_induction(
        &self,
        prompt: &Prompt,
        top: Option<u32>,
    ) -> Result<Vec<String>, LqlError> {
        let bound: Bound<'_> = self.v3_bound("INDUCTION")?;
        let ids = self.prompt_ids(&bound, prompt)?;
        let repeat = Repeat::find(&ids).ok_or_else(|| {
            LqlError::Execution(format!(
                "the prompt ({} tokens) does not end in a block of at least {MIN_BLOCK} tokens written \
                 twice, so there is no second pass to score",
                ids.len()
            ))
        })?;
        let spec = RunSpec {
            keep: Keep::From(repeat.second),
            next_token_logprobs: true,
            ..RunSpec::default()
        };
        let outcome = bound.run(&ids, &spec)?;
        let scores = scores(&outcome, &repeat);
        if scores.is_empty() {
            return Err(LqlError::Execution(
                "no softmax attention head recorded a distribution, so there is nothing to score"
                    .into(),
            ));
        }
        let name = match prompt {
            Prompt::Named(name) => name.as_str(),
            Prompt::Text(_) | Prompt::Tokens(_) => "the prompt",
        };
        let first_copy = repeat.second - repeat.block;
        let mut out = vec![
            format!(
                "{name}: {} tokens; positions {}-{} repeat positions {first_copy}-{} (a {}-token block)",
                ids.len(),
                repeat.second,
                repeat.len - 1,
                repeat.second - 1,
                repeat.block
            ),
            "p(next token), geometric mean over positions:".into(),
        ];
        if let Some(vocab) = bound.vocab() {
            out.push(format!(
                "  guessing at random    {}",
                probability(1.0 / vocab as f64)
            ));
        }
        out.push(format!(
            "  first time through    {}",
            probability(mean_probability(&outcome, repeat.first_pass()))
        ));
        out.push(format!(
            "  second time through   {}",
            probability(mean_probability(&outcome, repeat.second_pass()))
        ));
        let top = top.map_or(DEFAULT_HEADS, |t| t as usize);
        out.push(format!(
            "induction score (attention from each repeated token to the token after its first \
             occurrence), top {} of {} heads:",
            top.min(scores.len()),
            scores.len()
        ));
        for (layer, head, score) in scores.into_iter().take(top) {
            out.push(format!("  {:<7}{score:.3}", format!("L{layer}H{head}")));
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_block_is_the_largest_one_the_prompt_ends_in_twice() {
        // BOS, then 1 2 3 written twice.
        let repeat = Repeat::find(&[9, 1, 2, 3, 1, 2, 3]).unwrap();
        assert_eq!((repeat.block, repeat.second, repeat.len), (3, 4, 7));
        assert_eq!(repeat.first_pass(), 1..3);
        assert_eq!(repeat.second_pass(), 4..6);
        assert_eq!(repeat.induction_source(4), 2);
        // 50 + 50 after BOS, as the GPT-2 sequence: positions 1-49 and 51-99, sources d - 49.
        let ids: Vec<u32> = std::iter::once(0).chain((1..=50).chain(1..=50)).collect();
        let repeat = Repeat::find(&ids).unwrap();
        assert_eq!(repeat.first_pass(), 1..50);
        assert_eq!(repeat.second_pass(), 51..100);
        assert_eq!(repeat.induction_source(51), 2);
        // Nothing repeats, or only a one-token block does.
        assert_eq!(Repeat::find(&[1, 2, 3, 4]), None);
        assert_eq!(Repeat::find(&[1, 2, 2]), None);
    }

    #[test]
    fn probabilities_print_as_a_reader_compares_them() {
        assert_eq!(probability(0.8612), "0.86");
        assert_eq!(probability(1.0 / 50257.0), "2.0e-05");
        assert_eq!(probability(1.5e-6), "1.5e-06");
    }
}
