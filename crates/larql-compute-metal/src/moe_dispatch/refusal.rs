//! Why a GPU expert block was refused.

use larql_compute::{MoeGateRule, QuantFormat};

use crate::kernels::quant::UnservedExpertFormat;

/// A GPU expert block that cannot be computed correctly.
///
/// Every variant is decided before a command encoder exists. The alternative
/// to each is a finite, plausible hidden state that is missing an expert or
/// was computed by the wrong kernel.
#[derive(Debug, Clone, PartialEq)]
pub enum ExpertBlockRefusal {
    /// No Metal expert kernel reads this format on any path.
    UnservedFormat(UnservedExpertFormat),
    /// The format has a Metal kernel, but this entry point does not run it.
    FormatNotServedHere {
        format: QuantFormat,
        served: &'static [QuantFormat],
    },
    /// This entry point has no kernel for the layer's expert combine.
    GateRuleNotServed(MoeGateRule),
    /// A routed expert has no weight bytes in this process.
    MissingExpert { expert: usize },
    /// A routed expert's weight slice is shorter than its shape requires.
    ShortExpert {
        expert: usize,
        tensor: &'static str,
        got: usize,
        need: usize,
    },
    /// More experts were routed than the scratch was sized for.
    TooManyExperts { capacity: usize },
}

impl ExpertBlockRefusal {
    /// True when the request itself cannot be served, on any backend: the
    /// weights it needs are absent or truncated. The other variants are limits
    /// of the Metal kernels, and the CPU path can serve them.
    pub fn is_unresolvable_request(&self) -> bool {
        matches!(self, Self::MissingExpert { .. } | Self::ShortExpert { .. })
    }
}

impl std::fmt::Display for ExpertBlockRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnservedFormat(refusal) => refusal.fmt(f),
            Self::FormatNotServedHere { format, served } => write!(
                f,
                "this Metal expert path has no kernel for {format:?} expert weights; served: \
                 {served:?}. Run these experts on the CPU path."
            ),
            Self::GateRuleNotServed(rule) => write!(
                f,
                "this Metal expert path has no kernel for the {rule:?} expert combine; it serves \
                 plain SiLU and GELU gating. Run these experts on the CPU path."
            ),
            Self::MissingExpert { expert } => write!(
                f,
                "expert {expert} was routed to but its weights are not loaded here; send it to \
                 the shard that owns it, or re-extract the vindex"
            ),
            Self::ShortExpert {
                expert,
                tensor,
                got,
                need,
            } => write!(
                f,
                "expert {expert}'s {tensor} weights are truncated: {got} bytes, expected {need}; \
                 re-extract the vindex"
            ),
            Self::TooManyExperts { capacity } => write!(
                f,
                "more experts were routed than the expert scratch holds ({capacity}); split the \
                 request or run it on the CPU path"
            ),
        }
    }
}

impl std::error::Error for ExpertBlockRefusal {}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each message names what was refused and what to do about it, and only
    /// absent weights count as unservable everywhere.
    #[test]
    fn every_refusal_names_its_cause_and_a_way_out() {
        let served: &'static [QuantFormat] = &[QuantFormat::Q4_K];
        let cases = [
            (
                ExpertBlockRefusal::UnservedFormat(UnservedExpertFormat(QuantFormat::Q5_K)),
                ["Q5_K", "CPU"],
                false,
            ),
            (
                ExpertBlockRefusal::FormatNotServedHere {
                    format: QuantFormat::MXFP4,
                    served,
                },
                ["MXFP4", "CPU"],
                false,
            ),
            (
                ExpertBlockRefusal::GateRuleNotServed(MoeGateRule::ClampedGlu {
                    limit: 7.0,
                    alpha: 1.0,
                }),
                ["ClampedGlu", "CPU"],
                false,
            ),
            (
                ExpertBlockRefusal::MissingExpert { expert: 41 },
                ["41", "shard"],
                true,
            ),
            (
                ExpertBlockRefusal::ShortExpert {
                    expert: 7,
                    tensor: "down",
                    got: 10,
                    need: 20,
                },
                ["down", "re-extract"],
                true,
            ),
            (
                ExpertBlockRefusal::TooManyExperts { capacity: 8 },
                ["8", "split"],
                false,
            ),
        ];
        for (refusal, wants, unresolvable) in cases {
            let text = refusal.to_string();
            for want in wants {
                assert!(text.contains(want), "{text:?} does not mention {want:?}");
            }
            assert_eq!(refusal.is_unresolvable_request(), unresolvable, "{text}");
        }
    }
}
