//! The input and write points of a site, in the decode step: where an
//! intervention at one of them applies, and where a route's source is
//! kept (see [`super::super::intervene_points`]).

use super::super::backend::PlanBackend;
use super::super::intervene::{Firing, InterventionPlan};
use super::super::intervene_expr::BranchEval;
use super::super::intervene_points::{Point, PointAddress, PointTable};
use super::super::prepared::{PreparedLayer, PreparedNorm};
use super::HcSite;
use crate::error::VindexError;
use crate::format::vindex3::opplan::LayerFfn;

/// Apply the intervention declared at this point and position, if any,
/// to `value` (the branch input or the branch write), then keep the value
/// as executed when a route reads it.
#[allow(clippy::too_many_arguments)]
pub(super) fn at_point<B: PlanBackend + ?Sized>(
    backend: &B,
    interventions: &InterventionPlan,
    table: &mut PointTable,
    firings: &mut Vec<Firing>,
    layer: usize,
    site: HcSite,
    point: Point,
    position: usize,
    value: &mut [f32],
    branch: &mut BranchEval<'_>,
) -> Result<(), VindexError> {
    if let Some(intervention) = interventions.at_point(layer, site, point, position) {
        let routed = intervention.routed_value(
            value.len(),
            &|at| table.get(at).map(<[f32]>::to_vec),
            branch,
        )?;
        intervention.apply_routed(backend, value, routed.as_deref());
        firings.push(Firing {
            layer,
            site,
            point,
            position,
            kind: intervention.kind(),
        });
    }
    table.keep(PointAddress::new(layer, site, point), value);
    Ok(())
}

/// The branch evaluator of a point that is not an FFN write: admission
/// refuses a value that applies the branch anywhere else.
pub(super) fn no_branch(_: &[f32], _: bool) -> Result<Vec<f32>, VindexError> {
    Err(VindexError::Parse(
        "only an FFN write is computed from its own branch; admission should have refused this"
            .to_string(),
    ))
}

/// `norm(v)` with the scale of `actual`: for an RMSNorm, `g ⊙ v / rms(actual)`,
/// which is `norm(v) · rms(v) / rms(actual)` (each RMS with the norm's eps).
/// A norm of any other kind has no single scale to share and is refused.
fn shared_scale<B: PlanBackend + ?Sized>(
    backend: &B,
    norm: &PreparedNorm,
    v: &[f32],
    actual: &[f32],
) -> Result<Vec<f32>, VindexError> {
    if norm.kind() != larql_models::config::NormType::RmsNorm {
        return Err(VindexError::Parse(format!(
            "FFN SHARED fixes an RMSNorm's scale; this pre-FFN norm is {:?}, whose \
             normalisation is not one scale",
            norm.kind()
        )));
    }
    let rms = |x: &[f32]| {
        (x.iter().map(|v| f64::from(*v) * f64::from(*v)).sum::<f64>() / x.len().max(1) as f64
            + norm.eps())
        .sqrt()
    };
    let factor = (rms(v) / rms(actual)) as f32;
    Ok(norm
        .apply(backend, v)
        .into_iter()
        .map(|n| n * factor)
        .collect())
}

/// The layer's FFN branch on `v`, as the step runs it: pre-norm (with the
/// actual input's scale when `shared`), FFN, post-norm, residual scale.
#[allow(clippy::too_many_arguments)]
pub(super) fn ffn_branch<B: PlanBackend + ?Sized>(
    backend: &B,
    state: &PreparedLayer,
    layer: usize,
    op: &LayerFfn,
    residual_scale: Option<f32>,
    hidden: usize,
    actual: &[f32],
    v: &[f32],
    shared: bool,
) -> Result<Vec<f32>, VindexError> {
    let Some(ffn) = &state.ffn else {
        return Err(VindexError::Parse(format!(
            "layer {layer} carries no FFN operands to evaluate"
        )));
    };
    let normed = match (&state.pre_ffn, shared) {
        (Some(pre), false) => pre.apply(backend, v),
        (Some(pre), true) => shared_scale(backend, pre, v, actual)?,
        (None, false) => v.to_vec(),
        (None, true) => {
            return Err(VindexError::Parse(format!(
                "FFN SHARED fixes the pre-FFN norm's scale; layer {layer} reads its FFN without one"
            )))
        }
    };
    let out = ffn.apply_from_residual(op, backend, v, &normed, hidden)?;
    let mut out = match &state.post_ffn {
        Some(norm) => norm.apply(backend, &out),
        None => out,
    };
    super::super::scale_residual_delta(residual_scale, &mut out);
    Ok(out)
}

#[cfg(test)]
mod tests {
    /// Admission refuses a computed write anywhere but an FFN write, so this
    /// guard is unreachable from a plan; it still refuses rather than
    /// computing a value from the wrong branch.
    #[test]
    fn a_point_without_a_branch_refuses_to_compute_one() {
        let err = super::no_branch(&[1.0, 2.0], true).unwrap_err().to_string();
        assert!(err.contains("only an FFN write"), "{err}");
    }
}
