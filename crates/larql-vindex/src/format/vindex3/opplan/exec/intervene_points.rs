//! The three points of a sublayer site an intervention can address, and
//! the same-run route a point can be fed from.
//!
//! A site (`Attention`, `Ffn`) at a layer has three points, in execution
//! order:
//!
//! - **input**: the residual the branch reads, before its pre-norm.
//!   Changing it changes only what the branch reads; the stream the
//!   branch writes into is the original.
//! - **write**: what the branch adds to the residual, after any post-norm
//!   and residual scale. Changing it changes only what is added.
//! - **output**: the residual after the write. This is V3-INTERVENE-1's
//!   original address, and stays the default.
//!
//! A **route** feeds a point from another point of the same run at the
//! same position. It may read only a point that has already executed
//! when its target executes; admission refuses anything else, before
//! the first token.

use std::collections::{BTreeMap, BTreeSet};

use super::observe::SublayerSite;

/// Which point of a site an intervention addresses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum Point {
    /// The residual the branch reads, before its pre-norm.
    Input,
    /// What the branch adds to the residual.
    Write,
    /// The residual after the write.
    #[default]
    Output,
}

impl Point {
    /// The name a record spells this point with.
    pub fn name(self) -> &'static str {
        match self {
            Self::Input => "input",
            Self::Write => "write",
            Self::Output => "output",
        }
    }

    /// The byte the declaration hash spells this point with.
    pub(super) fn hash_byte(self) -> u8 {
        match self {
            Self::Input => 0,
            Self::Write => 1,
            Self::Output => 2,
        }
    }
}

/// One point of one site of one layer: where a route reads from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PointAddress {
    pub layer: usize,
    pub site: SublayerSite,
    pub point: Point,
}

/// The number of points a site has, so that `order` is dense.
const POINTS_PER_SITE: usize = 3;
/// The number of sites a layer has.
const SITES_PER_LAYER: usize = 2;

impl PointAddress {
    pub fn new(layer: usize, site: SublayerSite, point: Point) -> Self {
        Self { layer, site, point }
    }

    /// The point's place in one position's execution: layer by layer,
    /// attention before FFN, input before write before output. A route
    /// may read a point only from a strictly earlier place.
    pub fn order(&self) -> usize {
        let site = match self.site {
            SublayerSite::Attention => 0,
            SublayerSite::Ffn => 1,
        };
        let point = match self.point {
            Point::Input => 0,
            Point::Write => 1,
            Point::Output => 2,
        };
        (self.layer * SITES_PER_LAYER + site) * POINTS_PER_SITE + point
    }

    /// `L<layer> <site>.<point>`, for refusals.
    pub fn label(&self) -> String {
        let site = match self.site {
            SublayerSite::Attention => "attention",
            SublayerSite::Ffn => "ffn",
        };
        format!("layer {} {site}.{}", self.layer, self.point.name())
    }
}

/// The values of the points some route reads, for the position being
/// stepped. Empty, and never written, on a run that declares no route.
#[derive(Debug, Default)]
pub(super) struct PointTable {
    wanted: BTreeSet<PointAddress>,
    values: BTreeMap<PointAddress, Vec<f32>>,
}

impl PointTable {
    pub(super) fn wanting(wanted: impl IntoIterator<Item = PointAddress>) -> Self {
        Self {
            wanted: wanted.into_iter().collect(),
            values: BTreeMap::new(),
        }
    }

    /// Keep a point's value as executed, if some route reads it.
    pub(super) fn keep(&mut self, at: PointAddress, value: &[f32]) {
        if self.wanted.contains(&at) {
            self.values.insert(at, value.to_vec());
        }
    }

    pub(super) fn get(&self, at: &PointAddress) -> Option<&[f32]> {
        self.values.get(at).map(Vec::as_slice)
    }
}
