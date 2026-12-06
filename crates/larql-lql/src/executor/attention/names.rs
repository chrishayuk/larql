//! `LET`, `SHOW PROMPTS`, `SHOW CAPTURES`: the names a session holds.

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

/// Cached rows held by name: the rows, in the capture file's form, and where they came from.
#[derive(Debug, Clone)]
pub(crate) struct NamedCapture {
    pub(crate) file: CacheRowCaptureFile,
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
                "No captures. Take one with CAPTURE VALUES FROM <prompt> AT POSITION <n> HEAD <h> AS <name>;"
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
    let rows: Vec<String> = capture
        .file
        .captures
        .iter()
        .map(|e| format!("{} L{}H{}@{}", e.row, e.layer, e.kv_head, e.position))
        .collect();
    format!(
        "{} row(s): {}  from {}",
        rows.len(),
        rows.join(", "),
        capture.source
    )
}
