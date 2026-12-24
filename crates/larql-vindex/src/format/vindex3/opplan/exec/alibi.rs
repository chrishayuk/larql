//! ALiBi's bias on one head's scores, shared by every executor that forms
//! scores on the host.

use larql_models::config::{alibi_slope, PositionPolicy};

/// What a score loses per position of distance; absent unless the layer's
/// policy is [`PositionPolicy::Alibi`].
///
/// `transformers` adds `slope * key_position` to every score of a row,
/// which differs from `-slope * distance` by a constant of the row and so
/// not at all under the softmax that follows.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct DistanceBias(Option<f64>);

impl DistanceBias {
    pub(super) fn of_head(position: PositionPolicy, head: usize, heads: usize) -> Self {
        Self(match position {
            PositionPolicy::Alibi => alibi_slope(head, heads),
            _ => None,
        })
    }

    /// `score`, for a key `distance` positions before the query.
    pub(super) fn apply(self, score: f32, distance: usize) -> f32 {
        match self.0 {
            Some(slope) => score - (slope * distance as f64) as f32,
            None => score,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_alibi_discounts_distance_and_each_head_at_its_own_rate() {
        let none = DistanceBias::of_head(PositionPolicy::None, 0, 2);
        assert_eq!(none.apply(1.5, 7), 1.5);
        let at = |head| DistanceBias::of_head(PositionPolicy::Alibi, head, 2).apply(1.0, 4);
        assert_eq!((at(0), at(1)), (1.0 - 4.0 / 16.0, 1.0 - 4.0 / 256.0));
    }
}
