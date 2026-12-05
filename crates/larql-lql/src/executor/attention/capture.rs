//! `CAPTURE {VALUES | KEYS} … AS`, `EXPORT CAPTURE`, `IMPORT CAPTURE`, and `WITH`'s edits built into the
//! cache-row plan `vindex3 observe --intervene` builds from a declaration file.

use larql_vindex::format::vindex3::opplan::exec::intervene::VectorProvenance;
use larql_vindex::format::vindex3::opplan::exec::intervene_heads::HeadInterventionPlan;
use larql_vindex::format::vindex3::opplan::exec::intervene_rows::{
    CacheRow, CacheRowAddress, CacheRowIntervention,
};
use larql_vindex::format::vindex3::opplan::exec::intervene_rows_file::{
    CacheRowCaptureEntry, CacheRowCaptureFile,
};

use super::bound::{check_position, Bound, HeadSpace};
use super::names::{summarise, NamedCapture};
use super::runner::RunSpec;
use crate::ast::{HeadRef, Prompt, RowEdit, RowKind};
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
fn run_id(name: &str) -> String {
    format!("lql-capture-{name}")
}

/// Where a prompt came from, for `SHOW CAPTURES`.
fn origin(prompt: &Prompt) -> String {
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
            file,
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
        let text = serde_json::to_string(&capture.file)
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
            "{name} -> {output} ({} row(s))",
            capture.file.captures.len()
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
        let file: CacheRowCaptureFile = serde_json::from_str(&text)
            .map_err(|e| LqlError::exec(format!("{input} is not a cache-row capture file"), e))?;
        if file.captures.is_empty() {
            return Err(LqlError::Execution(format!("{input} holds no rows")));
        }
        for entry in &file.captures {
            row_of(entry)?;
            if !entry.hash_holds() {
                return Err(LqlError::Execution(format!(
                    "{input} is not what it says: the {} row at layer {} kv head {} position {} does \
                     not hash to its sha256",
                    entry.row, entry.layer, entry.kv_head, entry.position
                )));
            }
        }
        let capture = NamedCapture {
            file,
            source: format!("file {input}"),
        };
        let line = format!("{name}: {}", summarise(&capture));
        self.captures.insert(name.to_string(), capture);
        Ok(vec![line])
    }

    fn named_capture(&self, name: &str) -> Result<&NamedCapture, LqlError> {
        self.captures.get(name).ok_or_else(|| {
            let hint = if self.prompts.contains_key(name) {
                format!("`{name}` is a prompt, not a capture")
            } else {
                format!("no capture named `{name}`: take one with CAPTURE VALUES ... AS {name};")
            };
            LqlError::Execution(hint)
        })
    }

    /// `WITH`'s edits as the cache-row plan, and one line per edit saying what it replaces.
    pub(super) fn edit_plan(
        &self,
        bound: &Bound<'_>,
        edits: &[RowEdit],
        prompt_len: usize,
    ) -> Result<(HeadInterventionPlan, Vec<String>), LqlError> {
        let mut plan = HeadInterventionPlan::none();
        let mut lines = Vec::new();
        for edit in edits {
            let capture = self.named_capture(&edit.capture)?;
            let row = cache_row(edit.kind);
            for &head in &edit.heads {
                bound.check_head(head, HeadSpace::Kv)?;
            }
            for &position in &edit.positions {
                check_position(position, prompt_len)?;
            }
            let chosen: Vec<&CacheRowCaptureEntry> = capture
                .file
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
                    let more = capture.file.captures.iter().filter(|e| {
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
                    run_id: capture.file.run_id.clone(),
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
            lines.push(format!(
                "with {} {}: {}",
                edit.kind.word().to_lowercase(),
                edit.capture,
                heads.join(" ")
            ));
        }
        Ok((plan, lines))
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
