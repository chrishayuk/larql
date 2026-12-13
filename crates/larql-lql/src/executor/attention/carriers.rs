//! `CAPTURE {RESIDUAL | POST_ATTENTION} … AS` and `WITH RESIDUAL`: the residual stream at one position, kept as it
//! leaves a site of a layer and put back in another run — `vindex3 observe --capture <layer>:<site>:<pos>` and a
//! declaration's carrier (`site`) entries of kind `replace` (V3-INTERVENE-1).
//!
//! A replacement acts on the stream as it leaves the addressed site, at the addressed positions only. Everything
//! the layer computed before that point at that position — its attention, and the key and value it cached there —
//! is the run's own; every later layer at that position, and every later position that reads it, is recomputed
//! from the replaced stream.

use std::collections::BTreeSet;

use larql_vindex::format::vindex3::opplan::exec::intervene::{
    Address, Intervention, InterventionPlan, VectorProvenance,
};
use larql_vindex::format::vindex3::opplan::exec::intervene_file::{
    site_named, CarrierCaptureEntry, CarrierCaptureFile,
};
use larql_vindex::format::vindex3::opplan::exec::observe::SublayerSite;

use super::bound::{check_position, Bound};
use super::capture::{origin, run_id};
use super::names::{carrier_site_word, CaptureData, NamedCapture};
use super::runner::RunSpec;
use crate::ast::{CarrierSite, Edit, Prompt, ResidualEdit};
use crate::error::LqlError;
use crate::executor::Session;

fn sublayer(site: CarrierSite) -> SublayerSite {
    match site {
        CarrierSite::PostAttention => SublayerSite::Attention,
        CarrierSite::Residual => SublayerSite::Ffn,
    }
}

/// Refuse a layer the program does not have.
fn check_layer(bound: &Bound<'_>, layer: usize) -> Result<(), LqlError> {
    let count = bound.runtime.plan().layers.len();
    if layer >= count {
        return Err(LqlError::Execution(format!(
            "layer {layer}: the program has {count} layers (0-{})",
            count.saturating_sub(1)
        )));
    }
    Ok(())
}

impl Session {
    /// `CAPTURE {RESIDUAL | POST_ATTENTION} FROM <prompt> AT … {LAYER … | LAYERS (…)} AS <name>`.
    pub(crate) fn exec_capture_residual(
        &mut self,
        site: CarrierSite,
        prompt: &Prompt,
        positions: &[usize],
        layers: &[usize],
        name: &str,
    ) -> Result<Vec<String>, LqlError> {
        self.refuse_name_taken(name, "capture")?;
        let file = {
            let bound = self.v3_bound("CAPTURE RESIDUAL")?;
            let ids = self.prompt_ids(&bound, prompt)?;
            for &layer in layers {
                check_layer(&bound, layer)?;
            }
            for &position in positions {
                check_position(position, ids.len())?;
            }
            let addresses: Vec<(usize, SublayerSite, usize)> = layers
                .iter()
                .flat_map(|&l| positions.iter().map(move |&p| (l, sublayer(site), p)))
                .collect();
            let spec = RunSpec {
                carrier_capture: addresses.clone(),
                ..RunSpec::default()
            };
            let outcome = bound.run(&ids, &spec)?;
            CarrierCaptureFile::from_capture(&run_id(name), &outcome.carrier_captured, &addresses)
                .map_err(|missing| {
                LqlError::Execution(format!(
                    "the run never wrote {}: nothing was captured (a residual is read from a \
                         single-stream carrier)",
                    missing.join(", ")
                ))
            })?
        };
        let width = file.captures.first().map_or(0, |e| e.values.len());
        let line = format!(
            "{name}: {} residual(s), {width} wide, {} at layer {} position {}",
            file.captures.len(),
            site.name(),
            join(layers),
            join(positions)
        );
        let capture = NamedCapture {
            data: CaptureData::Residuals(file),
            source: origin(prompt),
        };
        self.captures.insert(name.to_string(), capture);
        Ok(vec![line])
    }

    /// The residual entries a `RESIDUAL` edit chooses: those at its layers, or every one.
    fn chosen_residuals<'c>(
        &'c self,
        edit: &ResidualEdit,
    ) -> Result<(&'c CarrierCaptureFile, Vec<&'c CarrierCaptureEntry>), LqlError> {
        let named = self.named_capture(&edit.capture)?;
        let CaptureData::Residuals(file) = &named.data else {
            return Err(LqlError::Execution(format!(
                "RESIDUAL {}: the capture holds {}, not residuals; take one with CAPTURE RESIDUAL",
                edit.capture,
                named.data.kind()
            )));
        };
        let chosen: Vec<&CarrierCaptureEntry> = file
            .captures
            .iter()
            .filter(|e| edit.layers.is_empty() || edit.layers.contains(&e.layer))
            .collect();
        if chosen.is_empty() {
            return Err(LqlError::Execution(format!(
                "RESIDUAL {}: the capture holds no residual at layer {}",
                edit.capture,
                join(&edit.layers)
            )));
        }
        Ok((file, chosen))
    }

    /// The sweep a `WITH` list asks for: the index of the one `RESIDUAL` edit that chooses residuals at more than
    /// one layer, and those layers, so the statement runs once per layer; refused when two edits would sweep.
    pub(super) fn sweep_layers(
        &self,
        edits: &[Edit],
    ) -> Result<Option<(usize, Vec<usize>)>, LqlError> {
        let mut sweep = None;
        for (index, edit) in edits.iter().enumerate() {
            let Edit::Residual(edit) = edit else {
                continue;
            };
            let (_, chosen) = self.chosen_residuals(edit)?;
            let layers: BTreeSet<usize> = chosen.iter().map(|e| e.layer).collect();
            if layers.len() > 1 {
                if sweep.is_some() {
                    return Err(LqlError::Execution(
                        "two RESIDUAL edits each name several layers; one may sweep, the other names \
                         one LAYER"
                            .into(),
                    ));
                }
                sweep = Some((index, layers.into_iter().collect()));
            }
        }
        Ok(sweep)
    }

    /// One `RESIDUAL` edit added to `plan`: each chosen residual replaces the stream where it was captured, or at
    /// `AT`'s positions.
    pub(super) fn residual_edit(
        &self,
        bound: &Bound<'_>,
        edit: &ResidualEdit,
        prompt_len: usize,
        mut plan: InterventionPlan,
    ) -> Result<(InterventionPlan, String), LqlError> {
        let (file, chosen) = self.chosen_residuals(edit)?;
        for &position in &edit.positions {
            check_position(position, prompt_len)?;
        }
        let mut placed = Vec::new();
        for entry in chosen {
            check_layer(bound, entry.layer)?;
            let site = site_named(&entry.site).ok_or_else(|| {
                LqlError::Execution(format!("unknown residual site `{}`", entry.site))
            })?;
            if !edit.positions.is_empty() {
                let more = file
                    .captures
                    .iter()
                    .filter(|e| e.layer == entry.layer && e.site == entry.site);
                if more.count() > 1 {
                    return Err(LqlError::Execution(format!(
                        "{} holds layer {} at more than one position, so AT cannot say which goes \
                         where; capture one position per layer",
                        edit.capture, entry.layer
                    )));
                }
            }
            let positions: Vec<usize> = if edit.positions.is_empty() {
                vec![entry.position]
            } else {
                edit.positions.clone()
            };
            let provenance = VectorProvenance::Captured {
                run_id: file.run_id.clone(),
                layer: entry.layer,
                site,
                position: entry.position,
                sha256: entry.sha256.clone(),
            };
            let address = Address::new(entry.layer, site, positions.iter().copied())?;
            plan = plan.with(Intervention::replace(
                address,
                entry.values.clone(),
                provenance,
            )?)?;
            placed.push(format!(
                "{} L{}@{}",
                carrier_site_word(&entry.site),
                entry.layer,
                join(&positions)
            ));
        }
        Ok((
            plan,
            format!("with residual {}: {}", edit.capture, placed.join(" ")),
        ))
    }
}

/// `edits` with the sweeping `RESIDUAL` edit, at `index`, narrowed to `layer`.
pub(super) fn at_layer(edits: &[Edit], index: usize, layer: usize) -> Vec<Edit> {
    edits
        .iter()
        .enumerate()
        .map(|(i, edit)| match edit {
            Edit::Residual(r) if i == index => Edit::Residual(ResidualEdit {
                layers: vec![layer],
                ..r.clone()
            }),
            other => other.clone(),
        })
        .collect()
}

fn join(values: &[usize]) -> String {
    values
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(",")
}
