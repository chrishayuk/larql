//! `LET`, `SHOW PROMPTS`, `SHOW CAPTURES`: the names a session holds.

use larql_vindex::format::vindex3::opplan::exec::intervene_file::{
    CarrierCaptureFile, HeadCaptureFile,
};
use larql_vindex::format::vindex3::opplan::exec::intervene_rows_file::CacheRowCaptureFile;

use crate::ast::PromptSource;
use crate::error::LqlError;
use crate::executor::Session;

/// How many characters of a prompt's text `SHOW PROMPTS` prints before eliding the rest.
const SHOWN_TEXT_CHARS: usize = 90;
/// How many ids of a token prompt `SHOW PROMPTS` prints before eliding the rest.
const SHOWN_IDS: usize = 8;

/// A prompt `LET` named.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum NamedPrompt {
    Text(String),
    Tokens(Vec<u32>),
}

/// What a capture holds, in the form of the CLI file of its kind.
#[derive(Debug, Clone)]
pub(crate) enum CaptureData {
    /// Cached K or V rows (`--capture-values-out` / `--capture-keys-out`).
    Rows(CacheRowCaptureFile),
    /// Query heads' mixed values, `ctx_h` (`--capture-heads-out`).
    Heads(HeadCaptureFile),
    /// The residual stream as it leaves a site (`--capture-out`).
    Residuals(CarrierCaptureFile),
    /// A site's mean input or write over a set of prompts (`CAPTURE SITE … MEAN`).
    SiteMean(super::sites::SiteMeanFile),
    /// Orthonormal directions for `PROJECT` (`IMPORT CAPTURE`).
    Basis(super::basis::BasisFile),
    /// One vector per position, for a `FROM` value (`IMPORT CAPTURE`).
    Vectors(super::vectors::VectorsFile),
}

impl CaptureData {
    /// How many vectors the capture holds.
    pub(crate) fn len(&self) -> usize {
        match self {
            CaptureData::Rows(file) => file.captures.len(),
            CaptureData::Heads(file) => file.captures.len(),
            CaptureData::Residuals(file) => file.captures.len(),
            CaptureData::SiteMean(file) => file.captures.len(),
            CaptureData::Basis(file) => file.captures.len(),
            CaptureData::Vectors(file) => file.captures.len(),
        }
    }

    /// What the capture holds, as a statement names it.
    pub(crate) fn kind(&self) -> &'static str {
        match self {
            CaptureData::Rows(_) => "cached rows",
            CaptureData::Heads(_) => "head outputs",
            CaptureData::Residuals(_) => "residuals",
            CaptureData::SiteMean(_) => "a site mean",
            CaptureData::Basis(_) => "a basis",
            CaptureData::Vectors(_) => "vectors by position",
        }
    }

    /// What one vector of the capture is called, for counts.
    pub(crate) fn unit(&self) -> &'static str {
        match self {
            CaptureData::Rows(_) => "row(s)",
            CaptureData::Heads(_) => "output(s)",
            CaptureData::Residuals(_) => "residual(s)",
            CaptureData::SiteMean(_) => "mean(s)",
            CaptureData::Basis(_) => "direction(s)",
            CaptureData::Vectors(_) => "vector(s)",
        }
    }
}

/// A capture held by name: the vectors, and where they came from.
#[derive(Debug, Clone)]
pub(crate) struct NamedCapture {
    pub(crate) data: CaptureData,
    /// `prompt <name>`, `TOKENS (…)`, `"<text>"` or `file <path>`.
    pub(crate) source: String,
}

/// Token ids separated by commas or whitespace.
pub(super) fn parse_ids(text: &str, origin: &str) -> Result<Vec<u32>, LqlError> {
    let ids = text
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|word| !word.is_empty())
        .map(|word| {
            word.parse::<u32>()
                .map_err(|_| LqlError::Execution(format!("{origin}: `{word}` is not a token id")))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if ids.is_empty() {
        return Err(LqlError::Execution(format!("{origin} holds no token ids")));
    }
    Ok(ids)
}

impl Session {
    /// The refusal for a name the other kind already holds.
    pub(super) fn refuse_name_taken(&self, name: &str, wanted: &str) -> Result<(), LqlError> {
        let held = if self.prompts.contains_key(name) && wanted != "prompt" {
            "prompt"
        } else if self.captures.contains_key(name) && wanted != "capture" {
            "capture"
        } else {
            return Ok(());
        };
        Err(LqlError::Execution(format!(
            "`{name}` already names a {held}; a {wanted} needs another name"
        )))
    }

    /// `LET <name> = …`.
    pub(crate) fn exec_let(
        &mut self,
        name: &str,
        source: &PromptSource,
    ) -> Result<Vec<String>, LqlError> {
        self.refuse_name_taken(name, "prompt")?;
        let prompt = match source {
            PromptSource::Text(text) => NamedPrompt::Text(text.clone()),
            PromptSource::Tokens(ids) => NamedPrompt::Tokens(ids.clone()),
            PromptSource::TokensFile(path) => {
                let text = std::fs::read_to_string(path)
                    .map_err(|e| LqlError::exec(format!("cannot read {path}"), e))?;
                NamedPrompt::Tokens(parse_ids(&text, path)?)
            }
        };
        let line = format!("{name} = {}", describe(&prompt));
        let replaced = self.prompts.insert(name.to_string(), prompt).is_some();
        Ok(vec![if replaced {
            format!("{line} (replaced)")
        } else {
            line
        }])
    }

    /// `SHOW PROMPTS`.
    pub(crate) fn exec_show_prompts(&self) -> Result<Vec<String>, LqlError> {
        if self.prompts.is_empty() {
            return Ok(vec![
                "No prompts. Name one with LET <name> = \"<text>\";".into()
            ]);
        }
        let width = self.prompts.keys().map(String::len).max().unwrap_or(0);
        Ok(self
            .prompts
            .iter()
            .map(|(name, prompt)| format!("{name:<width$}  {}", describe(prompt)))
            .collect())
    }

    /// `SHOW CAPTURES`.
    pub(crate) fn exec_show_captures(&self) -> Result<Vec<String>, LqlError> {
        if self.captures.is_empty() {
            return Ok(vec![
                "No captures. Take one with CAPTURE {VALUES | KEYS | HEAD OUTPUT} FROM <prompt> AT POSITION <n> HEAD <h> AS <name>;, \
                 CAPTURE {RESIDUAL | POST_ATTENTION} FROM <prompt> AT POSITION <n> LAYER <n> AS <name>; or \
                 CAPTURE SITE <site>.<point> LAYER <n> FROM (<prompt>, ...) MEAN AS <name>;, or read one with IMPORT CAPTURE."
                    .into(),
            ]);
        }
        let width = self.captures.keys().map(String::len).max().unwrap_or(0);
        Ok(self
            .captures
            .iter()
            .map(|(name, capture)| format!("{name:<width$}  {}", summarise(capture)))
            .collect())
    }
}

/// One line about a prompt: its text, or how many ids and the first few.
fn describe(prompt: &NamedPrompt) -> String {
    match prompt {
        NamedPrompt::Text(text) => {
            let shown: String = text.chars().take(SHOWN_TEXT_CHARS).collect();
            let more = if text.chars().count() > SHOWN_TEXT_CHARS {
                "..."
            } else {
                ""
            };
            format!("{shown:?}{more}")
        }
        NamedPrompt::Tokens(ids) => {
            let shown: Vec<String> = ids.iter().take(SHOWN_IDS).map(u32::to_string).collect();
            let more = if ids.len() > SHOWN_IDS { ", ..." } else { "" };
            format!("TOKENS ({}{more})  {} tokens", shown.join(", "), ids.len())
        }
    }
}

/// One line about a capture: its rows by kind, head and position, and where they came from.
pub(super) fn summarise(capture: &NamedCapture) -> String {
    let rows: Vec<String> = match &capture.data {
        CaptureData::Rows(file) => file
            .captures
            .iter()
            .map(|e| format!("{} L{}H{}@{}", e.row, e.layer, e.kv_head, e.position))
            .collect(),
        CaptureData::Heads(file) => file
            .captures
            .iter()
            .map(|e| format!("output L{}H{}@{}", e.layer, e.head, e.position))
            .collect(),
        CaptureData::Residuals(file) => file
            .captures
            .iter()
            .map(|e| format!("{} L{}@{}", carrier_site_word(&e.site), e.layer, e.position))
            .collect(),
        CaptureData::SiteMean(file) => file
            .captures
            .iter()
            .map(|e| format!("mean {} L{} over {} prompt(s)", e.point, e.layer, e.prompts))
            .collect(),
        CaptureData::Basis(file) => vec![format!(
            "{} wide",
            file.captures.first().map_or(0, |e| e.values.len())
        )],
        CaptureData::Vectors(file) => vec![format!(
            "{} wide at positions {}",
            file.captures.first().map_or(0, |e| e.values.len()),
            position_list(file.captures.iter().map(|e| e.position))
        )],
    };
    format!(
        "{} {}: {}  from {}",
        capture.data.len(),
        capture.data.unit(),
        rows.join(", "),
        capture.source
    )
}

/// Positions as `a-b` runs: `0-255` or `3, 7-9`.
fn position_list(positions: impl Iterator<Item = usize>) -> String {
    let mut sorted: Vec<usize> = positions.collect();
    sorted.sort_unstable();
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for p in sorted {
        match runs.last_mut() {
            Some((_, end)) if *end + 1 == p => *end = p,
            _ => runs.push((p, p)),
        }
    }
    runs.iter()
        .map(|&(a, b)| {
            if a == b {
                a.to_string()
            } else {
                format!("{a}-{b}")
            }
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// How a statement names a capture file's carrier site: `ffn` is the residual after the layer.
pub(super) fn carrier_site_word(site: &str) -> &str {
    match site {
        "ffn" => "residual",
        "attention" => "post_attention",
        other => other,
    }
}
