//! `CAPTURE {VALUES | KEYS} … AS`, `EXPORT CAPTURE`, `IMPORT CAPTURE`, and `WITH`'s edits built into the
//! plan `vindex3 observe --intervene` builds from a declaration file. Head-output captures and edits are in
//! `heads.rs`.

use larql_vindex::format::vindex3::opplan::exec::intervene::InterventionPlan;
use larql_vindex::format::vindex3::opplan::exec::intervene::VectorProvenance;
use larql_vindex::format::vindex3::opplan::exec::intervene_file::{
    site_named, CarrierCaptureFile, HeadCaptureFile,
};
use larql_vindex::format::vindex3::opplan::exec::intervene_heads::HeadInterventionPlan;
use larql_vindex::format::vindex3::opplan::exec::intervene_rows::{
    CacheRow, CacheRowAddress, CacheRowIntervention,
};
use larql_vindex::format::vindex3::opplan::exec::intervene_rows_file::{
    CacheRowCaptureEntry, CacheRowCaptureFile,
};

use super::bound::{check_position, Bound, HeadSpace};
use super::heads::zero_edit;
use super::names::{summarise, CaptureData, NamedCapture};
use super::runner::RunSpec;
use crate::ast::{Edit, HeadRef, Prompt, RowEdit, RowKind};
use crate::error::LqlError;
use crate::executor::Session;

/// The extension `EXPORT CAPTURE` writes.
const CAPTURE_EXTENSION: &str = "json";

fn cache_row(kind: RowKind) -> CacheRow {
    match kind {
        RowKind::Values => CacheRow::Value,
        RowKind::Keys => CacheRow::Key,
    }
}

/// The run id a capture taken in this session carries as provenance.
pub(super) fn run_id(name: &str) -> String {
    format!("lql-capture-{name}")
}

/// Where a prompt came from, for `SHOW CAPTURES`.
pub(super) fn origin(prompt: &Prompt) -> String {
    match prompt {
        Prompt::Named(name) => format!("prompt {name}"),
        Prompt::Text(text) => format!("{text:?}"),
        Prompt::Tokens(ids) => format!("TOKENS ({} ids)", ids.len()),
    }
}

impl Session {
    /// `CAPTURE {VALUES | KEYS} FROM <prompt> AT … HEADS … AS <name>`.
    pub(crate) fn exec_capture_rows(
        &mut self,
        kind: RowKind,
        prompt: &Prompt,
        positions: &[usize],
        heads: &[HeadRef],
        name: &str,
    ) -> Result<Vec<String>, LqlError> {
        self.refuse_name_taken(name, "capture")?;
        let row = cache_row(kind);
        let file = {
            let bound = self.v3_bound("CAPTURE")?;
            let ids = self.prompt_ids(&bound, prompt)?;
            for &head in heads {
                bound.check_head(head, HeadSpace::Kv)?;
            }
            for &position in positions {
                check_position(position, ids.len())?;
            }
            let addresses: Vec<CacheRowAddress> = heads
                .iter()
                .flat_map(|h| positions.iter().map(move |&p| (row, h.layer, h.head, p)))
                .collect();
            let spec = RunSpec {
                capture: addresses.clone(),
                ..RunSpec::default()
            };
            let outcome = bound.run(&ids, &spec)?;
            CacheRowCaptureFile::from_capture(&run_id(name), &outcome.captured, &addresses)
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
            "{name}: {} {} row(s), {width} wide, from {} at position {}",
            file.captures.len(),
            row.name(),
            heads.join(", "),
            positions.join(", ")
        );
        let capture = NamedCapture {
            data: CaptureData::Rows(file),
            source: origin(prompt),
        };
        self.captures.insert(name.to_string(), capture);
        Ok(vec![line])
    }

    /// `EXPORT CAPTURE <name> TO "<file>.json"`.
    pub(crate) fn exec_export_capture(
        &self,
        name: &str,
        output: &str,
    ) -> Result<Vec<String>, LqlError> {
        let capture = self.named_capture(name)?;
        let path = std::path::Path::new(output);
        if path.extension().and_then(|e| e.to_str()) != Some(CAPTURE_EXTENSION) {
            return Err(LqlError::Execution(format!(
                "EXPORT CAPTURE writes a .{CAPTURE_EXTENSION} file; {output} is not one"
            )));
        }
        let text = match &capture.data {
            CaptureData::Rows(file) => serde_json::to_string(file),
            CaptureData::Heads(file) => serde_json::to_string(file),
            CaptureData::Residuals(file) => serde_json::to_string(file),
            CaptureData::SiteMean(file) => serde_json::to_string(file),
            CaptureData::Basis(file) => serde_json::to_string(file),
            CaptureData::Vectors(file) => serde_json::to_string(file),
        }
        .map_err(|e| LqlError::exec("serialise the capture", e))?;
        // `create_new`: an existing file is refused, never overwritten.
        let mut out = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .map_err(|e| LqlError::exec(format!("cannot create {output}"), e))?;
        std::io::Write::write_all(&mut out, text.as_bytes())
            .map_err(|e| LqlError::exec(format!("cannot write {output}"), e))?;
        Ok(vec![format!(
            "{name} -> {output} ({} {})",
            capture.data.len(),
            capture.data.unit()
        )])
    }

    /// `IMPORT CAPTURE <name> FROM "<file>.json"`.
    pub(crate) fn exec_import_capture(
        &mut self,
        name: &str,
        input: &str,
    ) -> Result<Vec<String>, LqlError> {
        self.refuse_name_taken(name, "capture")?;
        let text = std::fs::read_to_string(input)
            .map_err(|e| LqlError::exec(format!("cannot read {input}"), e))?;
        let data = read_capture_file(&text, input)?;
        let capture = NamedCapture {
            data,
            source: format!("file {input}"),
        };
        let line = format!("{name}: {}", summarise(&capture));
        self.captures.insert(name.to_string(), capture);
        Ok(vec![line])
    }

    pub(super) fn named_capture(&self, name: &str) -> Result<&NamedCapture, LqlError> {
        self.captures.get(name).ok_or_else(|| {
            let hint = if self.prompts.contains_key(name) {
                format!("`{name}` is a prompt, not a capture")
            } else {
                format!(
                    "no capture named `{name}`: take one with CAPTURE {{VALUES | KEYS | HEAD OUTPUT | RESIDUAL | \
                     POST_ATTENTION}} ... AS {name}; or CAPTURE SITE ... MEAN AS {name};, or read one with \
                     IMPORT CAPTURE {name} FROM \"<file>.json\";"
                )
            };
            LqlError::Execution(hint)
        })
    }

    /// `WITH`'s edits as one plan, and one line per edit saying what it replaces. `steps` is how many positions
    /// the run steps, where a `ZERO` without `AT` applies.
    pub(super) fn edit_plan(
        &self,
        bound: &Bound<'_>,
        edits: &[Edit],
        prompt_len: usize,
        steps: usize,
    ) -> Result<(EditPlan, Vec<String>), LqlError> {
        let mut plan = HeadInterventionPlan::none();
        let mut carriers = InterventionPlan::none();
        let mut lines = Vec::new();
        for edit in edits {
            let line = match edit {
                Edit::Rows(edit) => {
                    let (next, line) = self.row_edit(bound, edit, prompt_len, plan)?;
                    plan = next;
                    line
                }
                Edit::Output(edit) => {
                    let (next, line) = self.output_edit(bound, edit, prompt_len, plan)?;
                    plan = next;
                    line
                }
                Edit::Zero(edit) => {
                    let (next, line) = zero_edit(bound, edit, prompt_len, steps, plan)?;
                    plan = next;
                    line
                }
                Edit::Edge(edit) => {
                    let (next, line) = super::heads::edge_edit(bound, edit, plan)?;
                    plan = next;
                    line
                }
                Edit::Residual(edit) => {
                    let (next, line) = self.residual_edit(bound, edit, prompt_len, carriers)?;
                    carriers = next;
                    line
                }
                Edit::Site(edit) => {
                    let (next, line) = self.site_edit(bound, edit, prompt_len, steps, carriers)?;
                    carriers = next;
                    line
                }
            };
            lines.push(line);
        }
        Ok((
            EditPlan {
                heads: plan,
                carriers,
            },
            lines,
        ))
    }

    /// One `VALUES` / `KEYS` edit added to `plan`.
    fn row_edit(
        &self,
        bound: &Bound<'_>,
        edit: &RowEdit,
        prompt_len: usize,
        mut plan: HeadInterventionPlan,
    ) -> Result<(HeadInterventionPlan, String), LqlError> {
        let named = self.named_capture(&edit.capture)?;
        let CaptureData::Rows(file) = &named.data else {
            return Err(LqlError::Execution(format!(
                "{} {}: the capture holds {}, not cached rows; use WITH OUTPUT",
                edit.kind.word(),
                edit.capture,
                named.data.kind()
            )));
        };
        let row = cache_row(edit.kind);
        for &head in &edit.heads {
            bound.check_head(head, HeadSpace::Kv)?;
        }
        for &position in &edit.positions {
            check_position(position, prompt_len)?;
        }
        let chosen: Vec<&CacheRowCaptureEntry> = file
            .captures
            .iter()
            .filter(|e| e.row == row.name())
            .filter(|e| {
                edit.heads.is_empty()
                    || edit
                        .heads
                        .iter()
                        .any(|h| h.layer == e.layer && h.head == e.kv_head)
            })
            .collect();
        if chosen.is_empty() {
            return Err(LqlError::Execution(format!(
                "{} {}: the capture holds no {} rows{}",
                edit.kind.word(),
                edit.capture,
                row.name(),
                if edit.heads.is_empty() {
                    String::new()
                } else {
                    " at those heads".into()
                }
            )));
        }
        let mut heads = Vec::new();
        for entry in chosen {
            if !edit.positions.is_empty() && edit.kind == RowKind::Values {
                let more = file.captures.iter().filter(|e| {
                    e.row == entry.row && e.layer == entry.layer && e.kv_head == entry.kv_head
                });
                if more.count() > 1 {
                    return Err(LqlError::Execution(format!(
                        "{} holds L{}H{} at more than one position, so AT cannot say which goes \
                         where; capture one position per head",
                        edit.capture, entry.layer, entry.kv_head
                    )));
                }
            }
            let positions: Vec<usize> = if edit.positions.is_empty() {
                vec![entry.position]
            } else {
                edit.positions.clone()
            };
            let provenance = VectorProvenance::CapturedCacheRow {
                row,
                run_id: file.run_id.clone(),
                layer: entry.layer,
                kv_head: entry.kv_head,
                position: entry.position,
                sha256: entry.sha256.clone(),
            };
            let intervention = CacheRowIntervention::replace(
                row,
                entry.layer,
                entry.kv_head,
                positions.iter().copied(),
                entry.values.clone(),
                provenance,
            )?;
            plan = plan.with_cache_row(intervention)?;
            let at: Vec<String> = positions.iter().map(usize::to_string).collect();
            heads.push(format!(
                "L{}H{}@{}",
                entry.layer,
                entry.kv_head,
                at.join(",")
            ));
        }
        let line = format!(
            "with {} {}: {}",
            edit.kind.word().to_lowercase(),
            edit.capture,
            heads.join(" ")
        );
        Ok((plan, line))
    }
}

/// What `WITH` declares: head and cache-row edits, and residual replacements.
pub(super) struct EditPlan {
    pub(super) heads: HeadInterventionPlan,
    pub(super) carriers: InterventionPlan,
}

/// A capture file of any kind, every vector's hash checked: cached rows carry `kv_head`, head outputs `head`.
fn read_capture_file(text: &str, input: &str) -> Result<CaptureData, LqlError> {
    let value: serde_json::Value = serde_json::from_str(text)
        .map_err(|e| LqlError::exec(format!("{input} is not JSON"), e))?;
    let Some(captures) = value.get("captures").and_then(|c| c.as_array()) else {
        return Err(LqlError::Execution(format!(
            "{input} is not a capture file: it has no `captures` list"
        )));
    };
    let Some(first) = captures.first() else {
        return Err(LqlError::Execution(format!("{input} holds no rows")));
    };
    let not_a = |what: &str, e: serde_json::Error| {
        LqlError::exec(format!("{input} is not a {what} capture file"), e)
    };
    let tampered = |what: String| {
        LqlError::Execution(format!(
            "{input} is not what it says: the {what} does not hash to its sha256"
        ))
    };
    if first.get("kv_head").is_some() {
        let file: CacheRowCaptureFile =
            serde_json::from_value(value).map_err(|e| not_a("cache-row", e))?;
        for entry in &file.captures {
            row_of(entry)?;
            if !entry.hash_holds() {
                return Err(tampered(format!(
                    "{} row at layer {} kv head {} position {}",
                    entry.row, entry.layer, entry.kv_head, entry.position
                )));
            }
        }
        Ok(CaptureData::Rows(file))
    } else if first.get("head").is_some() {
        let file: HeadCaptureFile = serde_json::from_value(value).map_err(|e| not_a("head", e))?;
        for entry in &file.captures {
            if !entry.hash_holds() {
                return Err(tampered(format!(
                    "head output at layer {} head {} position {}",
                    entry.layer, entry.head, entry.position
                )));
            }
        }
        Ok(CaptureData::Heads(file))
    } else if first.get("site").is_some() {
        let file: CarrierCaptureFile =
            serde_json::from_value(value).map_err(|e| not_a("residual", e))?;
        for entry in &file.captures {
            if site_named(&entry.site).is_none() {
                return Err(LqlError::Execution(format!(
                    "{input}: unknown site `{}`: expected `attention` or `ffn`",
                    entry.site
                )));
            }
            if !entry.hash_holds() {
                return Err(tampered(format!(
                    "residual at layer {} {} position {}",
                    entry.layer, entry.site, entry.position
                )));
            }
        }
        Ok(CaptureData::Residuals(file))
    } else if first.get("point").is_some() {
        let file: super::sites::SiteMeanFile =
            serde_json::from_value(value).map_err(|e| not_a("site mean", e))?;
        for entry in &file.captures {
            if entry.site_ref().is_none() {
                return Err(LqlError::Execution(format!(
                    "{input}: unknown point `{}`: expected one of {}",
                    entry.point,
                    crate::ast::SiteRef::NAMES.join(", ")
                )));
            }
            if !entry.hash_holds() {
                return Err(tampered(format!(
                    "mean {} at layer {}",
                    entry.point, entry.layer
                )));
            }
        }
        Ok(CaptureData::SiteMean(file))
    } else if first.get("direction").is_some() {
        let file: super::basis::BasisFile =
            serde_json::from_value(value).map_err(|e| not_a("basis", e))?;
        file.basis(input)?;
        Ok(CaptureData::Basis(file))
    } else if first.as_object().is_some_and(|entry| {
        entry.contains_key("position")
            && entry
                .keys()
                .all(|k| matches!(k.as_str(), "position" | "values" | "sha256"))
    }) {
        let file: super::vectors::VectorsFile =
            serde_json::from_value(value).map_err(|e| not_a("vector", e))?;
        file.check(input)?;
        Ok(CaptureData::Vectors(file))
    } else {
        Err(LqlError::Execution(format!(
            "{input} is not a capture file this session reads: its entries name none of `kv_head` (cached \
             rows), `head` (head outputs), `site` (residuals), `point` (site means), `direction` (a basis) or only `position` (vectors by position)"
        )))
    }
}

/// The row an entry names, refused unless it is `value` or `key`.
fn row_of(entry: &CacheRowCaptureEntry) -> Result<CacheRow, LqlError> {
    match entry.row.as_str() {
        "value" => Ok(CacheRow::Value),
        "key" => Ok(CacheRow::Key),
        other => Err(LqlError::Execution(format!(
            "unknown cache row `{other}`: expected `value` or `key`"
        ))),
    }
}
