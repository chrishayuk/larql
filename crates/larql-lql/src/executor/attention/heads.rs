//! `CAPTURE HEAD OUTPUT … AS`, and `WITH OUTPUT` / `WITH ZERO`: a query head's mixed value, `ctx_h`, kept by
//! name, put back somewhere else, or zeroed — `vindex3 observe --capture-heads` and a declaration's `head`
//! entries (V3-INTERVENE-2). `ctx_h` is the head's attention-weighted sum of values, before the output gate,
//! `o_proj`, any post-attention norm and any residual scale; on a model with none of those after `o_proj`
//! (GPT-2), replacing it replaces exactly what the head writes to the residual stream.

use larql_vindex::format::vindex3::opplan::exec::intervene::VectorProvenance;
use larql_vindex::format::vindex3::opplan::exec::intervene_file::{
    HeadCaptureEntry, HeadCaptureFile,
};
use larql_vindex::format::vindex3::opplan::exec::intervene_heads::{
    HeadAddress, HeadIntervention, HeadInterventionPlan,
};

use super::bound::{check_position, Bound, HeadSpace};
use super::capture::{origin, run_id};
use super::names::{CaptureData, NamedCapture};
use super::runner::RunSpec;
use crate::ast::{EdgeEdit, EdgeSourceRef, EdgeThen, HeadRef, OutputEdit, Prompt, ZeroEdit};
use crate::error::LqlError;
use crate::executor::Session;

impl Session {
    /// `CAPTURE HEAD OUTPUT FROM <prompt> AT … HEADS … AS <name>`.
    pub(crate) fn exec_capture_head_output(
        &mut self,
        prompt: &Prompt,
        positions: &[usize],
        heads: &[HeadRef],
        name: &str,
    ) -> Result<Vec<String>, LqlError> {
        self.refuse_name_taken(name, "capture")?;
        let file = {
            let bound = self.v3_bound("CAPTURE HEAD OUTPUT")?;
            let ids = self.prompt_ids(&bound, prompt)?;
            for &head in heads {
                bound.check_head(head, HeadSpace::Query)?;
            }
            for &position in positions {
                check_position(position, ids.len())?;
            }
            let addresses: Vec<(usize, usize, usize)> = heads
                .iter()
                .flat_map(|h| positions.iter().map(move |&p| (h.layer, h.head, p)))
                .collect();
            let spec = RunSpec {
                head_capture: addresses.clone(),
                ..RunSpec::default()
            };
            let outcome = bound.run(&ids, &spec)?;
            HeadCaptureFile::from_capture(&run_id(name), &outcome.head_captured, &addresses)
                .map_err(|missing| {
                    LqlError::Execution(format!(
                        "the run never reached {}: nothing was captured",
                        missing.join(", ")
                    ))
                })?
        };
        let width = file.captures.first().map_or(0, |e| e.values.len());
        let heads: Vec<String> = heads.iter().map(HeadRef::to_string).collect();
        let positions: Vec<String> = positions.iter().map(usize::to_string).collect();
        let line = format!(
            "{name}: {} head output(s), {width} wide, from {} at position {}",
            file.captures.len(),
            heads.join(", "),
            positions.join(", ")
        );
        let capture = NamedCapture {
            data: CaptureData::Heads(file),
            source: origin(prompt),
        };
        self.captures.insert(name.to_string(), capture);
        Ok(vec![line])
    }

    /// One `OUTPUT` edit added to `plan`: each chosen head's captured `ctx_h` replaces the head's own, where it
    /// was captured or at `AT`'s positions.
    pub(super) fn output_edit(
        &self,
        bound: &Bound<'_>,
        edit: &OutputEdit,
        prompt_len: usize,
        mut plan: HeadInterventionPlan,
    ) -> Result<(HeadInterventionPlan, String), LqlError> {
        let named = self.named_capture(&edit.capture)?;
        let CaptureData::Heads(file) = &named.data else {
            return Err(LqlError::Execution(format!(
                "OUTPUT {}: the capture holds {}, not head outputs; use WITH VALUES or WITH KEYS",
                edit.capture,
                named.data.kind()
            )));
        };
        for &head in &edit.heads {
            bound.check_head(head, HeadSpace::Query)?;
        }
        for &position in &edit.positions {
            check_position(position, prompt_len)?;
        }
        let chosen: Vec<&HeadCaptureEntry> = file
            .captures
            .iter()
            .filter(|e| {
                edit.heads.is_empty()
                    || edit
                        .heads
                        .iter()
                        .any(|h| h.layer == e.layer && h.head == e.head)
            })
            .collect();
        if chosen.is_empty() {
            return Err(LqlError::Execution(format!(
                "OUTPUT {}: the capture holds no output at those heads",
                edit.capture
            )));
        }
        let mut placed = Vec::new();
        for entry in chosen {
            if !edit.positions.is_empty() {
                let more = file
                    .captures
                    .iter()
                    .filter(|e| e.layer == entry.layer && e.head == entry.head);
                if more.count() > 1 {
                    return Err(LqlError::Execution(format!(
                        "{} holds L{}H{} at more than one position, so AT cannot say which goes \
                         where; capture one position per head",
                        edit.capture, entry.layer, entry.head
                    )));
                }
            }
            let positions: Vec<usize> = if edit.positions.is_empty() {
                vec![entry.position]
            } else {
                edit.positions.clone()
            };
            let provenance = VectorProvenance::CapturedHead {
                run_id: file.run_id.clone(),
                layer: entry.layer,
                head: entry.head,
                position: entry.position,
                sha256: entry.sha256.clone(),
            };
            let address = HeadAddress::new(entry.layer, entry.head, positions.iter().copied())?;
            let intervention =
                HeadIntervention::replace(address, entry.values.clone(), provenance)?;
            plan = plan.with(intervention)?;
            placed.push(format!(
                "L{}H{}@{}",
                entry.layer,
                entry.head,
                join(&positions)
            ));
        }
        Ok((
            plan,
            format!("with output {}: {}", edit.capture, placed.join(" ")),
        ))
    }
}

/// One `ZERO` edit added to `plan`: each head's `ctx_h` zeroed at `AT`'s positions, or at every position the
/// run steps.
pub(super) fn zero_edit(
    bound: &Bound<'_>,
    edit: &ZeroEdit,
    prompt_len: usize,
    steps: usize,
    mut plan: HeadInterventionPlan,
) -> Result<(HeadInterventionPlan, String), LqlError> {
    for &head in &edit.heads {
        bound.check_head(head, HeadSpace::Query)?;
    }
    for &position in &edit.positions {
        check_position(position, prompt_len)?;
    }
    let (positions, at): (Vec<usize>, String) = if edit.positions.is_empty() {
        ((0..steps).collect(), "every position".into())
    } else {
        (
            edit.positions.clone(),
            format!("position {}", join(&edit.positions)),
        )
    };
    for &head in &edit.heads {
        let address = HeadAddress::new(head.layer, head.head, positions.iter().copied())?;
        plan = plan.with(HeadIntervention::zero(address))?;
    }
    let heads: Vec<String> = edit.heads.iter().map(HeadRef::to_string).collect();
    Ok((plan, format!("with zero: {} at {at}", heads.join(" "))))
}

/// One `EDGE` edit added to `plan`: each head executed as a fixed edge at every position the run steps.
pub(super) fn edge_edit(
    bound: &Bound<'_>,
    edit: &EdgeEdit,
    mut plan: HeadInterventionPlan,
) -> Result<(HeadInterventionPlan, String), LqlError> {
    use larql_vindex::format::vindex3::opplan::exec::fixed_edge::{
        EdgeAction, EdgeRule, EdgeSource, FixedEdge,
    };
    let engine = |sources: &[(EdgeSourceRef, f32)]| -> Vec<(EdgeSource, f32)> {
        sources
            .iter()
            .map(|&(s, w)| {
                let s = match s {
                    EdgeSourceRef::Offset(k) => EdgeSource::Offset(k),
                    EdgeSourceRef::Position(n) => EdgeSource::Position(n),
                };
                (s, w)
            })
            .collect()
    };
    let mut rules = Vec::new();
    for rule in &edit.rules {
        let then = match &rule.then {
            EdgeThen::Dense => EdgeAction::Dense,
            EdgeThen::Sources(sources) => EdgeAction::Sources(engine(sources)),
        };
        rules.push(EdgeRule::new(
            rule.offset,
            rule.tokens.iter().copied(),
            then,
        )?);
    }
    for &head in &edit.heads {
        bound.check_head(head, HeadSpace::Query)?;
        let edge = rules.iter().cloned().fold(
            FixedEdge::new(head.layer, head.head, engine(&edit.sources))?,
            FixedEdge::with_rule,
        );
        plan = plan.with_edge(edge)?;
    }
    let heads: Vec<String> = edit.heads.iter().map(HeadRef::to_string).collect();
    let described: Vec<String> = edit
        .sources
        .iter()
        .map(|&(s, w)| match s {
            EdgeSourceRef::Offset(k) => format!("offset {k} ×{w}"),
            EdgeSourceRef::Position(n) => format!("position {n} ×{w}"),
        })
        .collect();
    let when = if edit.rules.is_empty() {
        String::new()
    } else {
        format!(", {} rule(s)", edit.rules.len())
    };
    Ok((
        plan,
        format!(
            "with edge: {} ← {}{when}",
            heads.join(" "),
            described.join(", ")
        ),
    ))
}

fn join(positions: &[usize]) -> String {
    positions
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(",")
}
