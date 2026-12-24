//! `WITH SITE …` and `CAPTURE SITE … MEAN`: a sublayer's input or write, zeroed, routed from another point of
//! the same run, or replaced by its mean over a set of prompts (`docs/site-interventions.md`).
//!
//! A changed input changes only what the branch reads; the stream it writes into is the run's own. A changed write
//! changes only what the branch adds. Each position is one declared intervention, so a run's declared count is the
//! positions it changes and must equal the count that fired.

use larql_vindex::format::vindex3::opplan::exec::intervene::{
    vector_sha256, Address, Intervention, InterventionPlan, VectorProvenance,
};
use std::sync::Arc;

use larql_vindex::format::vindex3::opplan::exec::intervene_expr::{Basis, Expr, Vector};
use larql_vindex::format::vindex3::opplan::exec::intervene_points::{Point, PointAddress};
use larql_vindex::format::vindex3::opplan::exec::observe::SublayerSite;
use serde::{Deserialize, Serialize};

use super::bound::{check_position, Bound};
use super::capture::origin;
use super::names::{CaptureData, NamedCapture};
use super::runner::{Residuals, RunSpec, Write};
use crate::ast::{Prompt, SiteEdit, SiteExpr, SitePoint, SiteRef, SiteValue, SublayerName};
use crate::error::LqlError;
use crate::executor::Session;
use larql_models::config::SublayerOrder;

/// A site's mean input or write, as `EXPORT CAPTURE` writes it: one entry, its `point` naming `<site>.<point>`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct SiteMeanFile {
    pub(crate) captures: Vec<SiteMeanEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct SiteMeanEntry {
    /// `<site>.<point>`, e.g. `ffn.write`.
    pub(crate) point: String,
    pub(crate) layer: usize,
    /// How many prompts the mean is over; each prompt's positions are averaged first.
    pub(crate) prompts: usize,
    /// How many positions in all.
    pub(crate) positions: usize,
    pub(crate) values: Vec<f32>,
    pub(crate) sha256: String,
}

impl SiteMeanEntry {
    /// Whether the values hash to the declared sha256.
    pub(crate) fn hash_holds(&self) -> bool {
        vector_sha256(&self.values) == self.sha256
    }

    /// The site and point it names, if it names one.
    pub(crate) fn site_ref(&self) -> Option<SiteRef> {
        SiteRef::parse_name(&self.point).map(|(site, point)| SiteRef {
            site,
            point,
            layer: self.layer,
        })
    }
}

fn sublayer(site: SublayerName) -> SublayerSite {
    match site {
        SublayerName::Attention => SublayerSite::Attention,
        SublayerName::Ffn => SublayerSite::Ffn,
    }
}

fn point(point: SitePoint) -> Point {
    match point {
        SitePoint::Input => Point::Input,
        SitePoint::Write => Point::Write,
    }
}

fn point_address(at: &SiteRef) -> PointAddress {
    PointAddress::new(at.layer, sublayer(at.site), point(at.point))
}

/// Refuse a layer the program does not have, or an FFN point of a layer without an FFN.
fn check_site(bound: &Bound<'_>, at: &SiteRef) -> Result<(), LqlError> {
    let layers = &bound.runtime.plan().layers;
    let Some(layer) = layers.get(at.layer) else {
        return Err(LqlError::Execution(format!(
            "{}: the program has {} layers (0-{})",
            at.label(),
            layers.len(),
            layers.len().saturating_sub(1)
        )));
    };
    if at.site == SublayerName::Ffn && layer.ffn.is_none() {
        return Err(LqlError::Execution(format!(
            "{}: layer {} declares no FFN program",
            at.label(),
            at.layer
        )));
    }
    Ok(())
}

/// The value of a point at a position, read from a run that kept the residual there.
fn point_value(
    residual: &Residuals,
    at: &SiteRef,
    position: usize,
    order: SublayerOrder,
) -> Option<Vec<f32>> {
    let write = |layer: usize, site: SublayerSite| residual.writes.get(&(layer, site, position));
    match (at.site, at.point) {
        (site, SitePoint::Write) => write(at.layer, sublayer(site)).map(|w| w.delta.clone()),
        (SublayerName::Ffn, SitePoint::Input) if order == SublayerOrder::Sequential => {
            write(at.layer, SublayerSite::Attention).map(Write::leaving)
        }
        // A parallel block's FFN reads what its attention reads: the residual entering the layer.
        (_, SitePoint::Input) => match at.layer.checked_sub(1) {
            None => residual.embedding.get(&position).cloned(),
            // The layer before ends at its FFN write, or at its attention write when it has no FFN.
            Some(before) => write(before, SublayerSite::Ffn)
                .or_else(|| write(before, SublayerSite::Attention))
                .map(Write::leaving),
        },
    }
}

impl Session {
    /// `CAPTURE SITE <site>.<point> LAYER <n> FROM (<prompt>, …) MEAN AS <name>`.
    pub(crate) fn exec_capture_site(
        &mut self,
        target: &SiteRef,
        prompts: &[Prompt],
        name: &str,
    ) -> Result<Vec<String>, LqlError> {
        self.refuse_name_taken(name, "capture")?;
        if prompts.is_empty() {
            return Err(LqlError::Execution(
                "CAPTURE SITE … MEAN needs at least one prompt".into(),
            ));
        }
        let (sum, positions) = {
            let bound = self.v3_bound("CAPTURE SITE")?;
            check_site(&bound, target)?;
            let order = bound.runtime.plan().layers[target.layer].sublayer_order;
            let mut sum: Vec<f64> = Vec::new();
            let mut positions = 0usize;
            for prompt in prompts {
                let ids = self.prompt_ids(&bound, prompt)?;
                let spec = RunSpec {
                    residual_at: (0..ids.len()).collect(),
                    ..RunSpec::default()
                };
                let outcome = bound.run(&ids, &spec)?;
                let mut prompt_sum: Vec<f64> = Vec::new();
                for position in 0..ids.len() {
                    let value = point_value(&outcome.residual, target, position, order)
                        .ok_or_else(|| {
                            LqlError::Execution(format!(
                                "the run never reported {} at position {position}",
                                target.label()
                            ))
                        })?;
                    if prompt_sum.is_empty() {
                        prompt_sum = vec![0.0; value.len()];
                    }
                    for (s, v) in prompt_sum.iter_mut().zip(&value) {
                        *s += f64::from(*v);
                    }
                }
                if sum.is_empty() {
                    sum = vec![0.0; prompt_sum.len()];
                }
                // Each prompt's positions are averaged first, so a long prompt weighs what a short one does.
                for (s, p) in sum.iter_mut().zip(&prompt_sum) {
                    *s += p / ids.len() as f64;
                }
                positions += ids.len();
            }
            (sum, positions)
        };
        let values: Vec<f32> = sum
            .iter()
            .map(|s| (s / prompts.len() as f64) as f32)
            .collect();
        let entry = SiteMeanEntry {
            point: target.name().to_string(),
            layer: target.layer,
            prompts: prompts.len(),
            positions,
            sha256: vector_sha256(&values),
            values,
        };
        let line = format!(
            "{name}: mean {} over {} prompt(s), {positions} position(s), {} wide",
            target.label(),
            prompts.len(),
            entry.values.len()
        );
        let source = match prompts {
            [one] => origin(one),
            many => format!("{} prompts", many.len()),
        };
        let capture = NamedCapture {
            data: CaptureData::SiteMean(SiteMeanFile {
                captures: vec![entry],
            }),
            source,
        };
        self.captures.insert(name.to_string(), capture);
        Ok(vec![line])
    }

    /// One `SITE` edit added to `plan`: one intervention per position, every stepped position when `AT` is absent.
    pub(super) fn site_edit(
        &self,
        bound: &Bound<'_>,
        edit: &SiteEdit,
        prompt_len: usize,
        steps: usize,
        mut plan: InterventionPlan,
    ) -> Result<(InterventionPlan, String), LqlError> {
        let target = &edit.target;
        check_site(bound, target)?;
        for &position in &edit.positions {
            check_position(position, prompt_len)?;
        }
        let positions: Vec<usize> = if edit.positions.is_empty() {
            (0..steps).collect()
        } else {
            edit.positions.clone()
        };
        let (value, what) = match &edit.value {
            SiteValue::Zero => (None, "zero".to_string()),
            SiteValue::From(expr) => (Some(Err(expr)), format!("from {expr}")),
            SiteValue::Using(name) => {
                let entry = self.site_mean(name, target)?;
                (Some(Ok(entry)), format!("using {name}"))
            }
        };
        for &position in &positions {
            let address = Address::new(target.layer, sublayer(target.site), [position])?
                .at_point(point(target.point));
            let intervention = match &value {
                None => Intervention::zero(address),
                Some(Err(expr)) => {
                    let names = Names {
                        basis: &|n| self.basis(n),
                        vector: &|n| self.vector_at(n, position),
                    };
                    Intervention::computed(address, engine_expr(bound, target, expr, &names)?)
                }
                Some(Ok(entry)) => Intervention::replace(
                    address,
                    entry.values.clone(),
                    VectorProvenance::Literal {
                        sha256: entry.sha256.clone(),
                    },
                )?,
            };
            plan = plan.with(intervention)?;
        }
        Ok((
            plan,
            format!(
                "with site {} {what} at {} position(s)",
                target.label(),
                positions.len()
            ),
        ))
    }

    /// The mean capture `USING` names, refused unless it holds this site, point and layer.
    fn site_mean(&self, name: &str, target: &SiteRef) -> Result<SiteMeanEntry, LqlError> {
        let named = self.named_capture(name)?;
        let CaptureData::SiteMean(file) = &named.data else {
            return Err(LqlError::Execution(format!(
                "{name} holds {}, not a site mean: take one with CAPTURE SITE … MEAN",
                named.data.kind()
            )));
        };
        let entry = file
            .captures
            .first()
            .ok_or_else(|| LqlError::Execution(format!("{name} holds no mean")))?;
        if entry.site_ref() != Some(*target) {
            return Err(LqlError::Execution(format!(
                "{name} is the mean of {} L{}, not of {}",
                entry.point,
                entry.layer,
                target.label()
            )));
        }
        Ok(entry.clone())
    }
}

/// How a value's names resolve: a basis for `PROJECT`, and a vector capture at the edit's position.
struct Names<'a> {
    basis: &'a dyn Fn(&str) -> Result<Arc<Basis>, LqlError>,
    vector: &'a dyn Fn(&str) -> Result<Arc<Vector>, LqlError>,
}

/// A `FROM` value in the engine's form at one position: every point checked, `EMBEDDING` as layer 0's attention
/// input, a vector capture's name as its vector there, and `FFN` refused anywhere but an FFN write (the branch is
/// the addressed layer's own).
fn engine_expr(
    bound: &Bound<'_>,
    target: &SiteRef,
    expr: &SiteExpr,
    names: &Names<'_>,
) -> Result<Expr, LqlError> {
    let sub = |e: &SiteExpr| engine_expr(bound, target, e, names);
    Ok(match expr {
        SiteExpr::Zero => Expr::Zero,
        SiteExpr::Embedding => Expr::Point(point_address(&SiteRef {
            site: SublayerName::Attention,
            point: SitePoint::Input,
            layer: 0,
        })),
        SiteExpr::Point(at) => {
            check_site(bound, at)?;
            Expr::Point(point_address(at))
        }
        SiteExpr::Ffn { arg, shared } => {
            if (target.site, target.point) != (SublayerName::Ffn, SitePoint::Write) {
                return Err(LqlError::Execution(format!(
                    "FFN (...) is the addressed layer's own FFN branch, so it computes an ffn.write; {} is not one",
                    target.label()
                )));
            }
            Expr::Branch {
                arg: Box::new(sub(arg)?),
                shared: *shared,
            }
        }
        SiteExpr::Scale(c, e) => Expr::Scale(*c, Box::new(sub(e)?)),
        SiteExpr::Project { arg, basis: name } => Expr::Project {
            arg: Box::new(sub(arg)?),
            basis: (names.basis)(name)?,
        },
        SiteExpr::Vector(name) => Expr::Vector((names.vector)(name)?),
        SiteExpr::Sum(terms) => Expr::Sum(terms.iter().map(sub).collect::<Result<_, _>>()?),
    })
}
