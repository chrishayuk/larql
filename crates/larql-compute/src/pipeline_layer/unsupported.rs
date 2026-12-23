//! Why a layer has no executable pipeline spec.

use crate::attention::rope::UnsupportedPosition;
use crate::UnsupportedRouting;

/// The model declares something no kernel here computes. Returned instead of a
/// spec built from a substitute, which would run a different model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UnsupportedLayer {
    Routing(UnsupportedRouting),
    Position(UnsupportedPosition),
}

impl std::fmt::Display for UnsupportedLayer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Routing(e) => e.fmt(f),
            Self::Position(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for UnsupportedLayer {}

impl From<UnsupportedRouting> for UnsupportedLayer {
    fn from(e: UnsupportedRouting) -> Self {
        Self::Routing(e)
    }
}

impl From<UnsupportedPosition> for UnsupportedLayer {
    fn from(e: UnsupportedPosition) -> Self {
        Self::Position(e)
    }
}
