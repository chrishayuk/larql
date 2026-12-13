//! What the attention statements need from a VINDEX3 binding: the runtime, the tokenizer when there is one,
//! prompts resolved to ids, heads checked against the plan, and tokens labelled for a reader.

use larql_vindex::format::vindex3::knowledge::KnowledgeOverlay;
use larql_vindex::tokenizers::Tokenizer;

use super::names::NamedPrompt;
use crate::ast::{HeadRef, Prompt};
use crate::error::LqlError;
use crate::executor::vindex3::{encode_raw_prompt, V3Runtime};
use crate::executor::{Backend, Session};

/// Which head count a head is checked against.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum HeadSpace {
    /// A query head: what `ATTENTION`, `INDUCTION` and `WATCH` read.
    Query,
    /// A KV head: whose cached row `VALUES` and `KEYS` read or replace.
    Kv,
}

/// A VINDEX3 binding, as the attention statements see it.
pub(super) struct Bound<'a> {
    pub(super) runtime: &'a V3Runtime,
    pub(super) tokenizer: Option<&'a Tokenizer>,
    pub(super) overlay: &'a KnowledgeOverlay,
    bos: Option<u32>,
}

impl Session {
    /// The binding `statement` runs on, or the refusal.
    pub(super) fn v3_bound(&self, statement: &str) -> Result<Bound<'_>, LqlError> {
        match &self.backend {
            Backend::Vindex3 {
                runtime,
                tokenizer,
                overlay,
                bos_token,
                ..
            } => Ok(Bound {
                runtime,
                tokenizer: tokenizer.as_ref(),
                overlay,
                bos: *bos_token,
            }),
            Backend::None => Err(LqlError::NoBackend),
            _ => Err(LqlError::Execution(format!(
                "{statement} steps a VINDEX3 container's program, and this session is not bound to one"
            ))),
        }
    }

    /// The ids `prompt` runs as.
    pub(super) fn prompt_ids(
        &self,
        bound: &Bound<'_>,
        prompt: &Prompt,
    ) -> Result<Vec<u32>, LqlError> {
        let ids = match prompt {
            Prompt::Text(text) => bound.encode(text)?,
            Prompt::Tokens(ids) => ids.clone(),
            Prompt::Named(name) => match self.prompts.get(name) {
                Some(NamedPrompt::Text(text)) => bound.encode(text)?,
                Some(NamedPrompt::Tokens(ids)) => ids.clone(),
                None => return Err(self.unknown_prompt(name)),
            },
        };
        bound.check_ids(&ids)?;
        Ok(ids)
    }

    /// The text a prompt stands for, when it is text: what a statement that takes only text runs.
    pub(crate) fn prompt_text(&self, prompt: &Prompt) -> Result<Option<String>, LqlError> {
        match prompt {
            Prompt::Text(text) => Ok(Some(text.clone())),
            Prompt::Tokens(_) => Ok(None),
            Prompt::Named(name) => match self.prompts.get(name) {
                Some(NamedPrompt::Text(text)) => Ok(Some(text.clone())),
                Some(NamedPrompt::Tokens(_)) => Ok(None),
                None => Err(self.unknown_prompt(name)),
            },
        }
    }

    fn unknown_prompt(&self, name: &str) -> LqlError {
        LqlError::Execution(if self.captures.contains_key(name) {
            format!("`{name}` is a capture, not a prompt")
        } else {
            format!("no prompt named `{name}`: name one with LET {name} = \"<text>\";")
        })
    }
}

impl Bound<'_> {
    fn encode(&self, text: &str) -> Result<Vec<u32>, LqlError> {
        let tokenizer = self.tokenizer.ok_or_else(|| {
            LqlError::Execution(
                "a text prompt needs a tokenizer and this container carries no tokenizer.json; \
                 give TOKENS (<id>, ...) instead"
                    .into(),
            )
        })?;
        Ok(encode_raw_prompt(tokenizer, text, self.bos)?)
    }

    fn check_ids(&self, ids: &[u32]) -> Result<(), LqlError> {
        if ids.is_empty() {
            return Err(LqlError::Execution("the prompt holds no tokens".into()));
        }
        if let Some(embedding) = &self.runtime.plan().embedding {
            if let Some(bad) = ids.iter().find(|&&id| id as usize >= embedding.vocab_size) {
                return Err(LqlError::Execution(format!(
                    "token id {bad} is outside the vocabulary (0-{})",
                    embedding.vocab_size - 1
                )));
            }
        }
        Ok(())
    }

    /// The vocabulary size, for the chance a uniform guess has.
    pub(super) fn vocab(&self) -> Option<usize> {
        self.runtime.plan().embedding.as_ref().map(|e| e.vocab_size)
    }

    /// `head`, refused unless its layer is softmax attention with that head.
    pub(super) fn check_head(&self, head: HeadRef, space: HeadSpace) -> Result<(), LqlError> {
        let layers = &self.runtime.plan().layers;
        let layer = layers.get(head.layer).ok_or_else(|| {
            LqlError::Execution(format!(
                "{head}: the program has {} layers (0-{})",
                layers.len(),
                layers.len().saturating_sub(1)
            ))
        })?;
        let op = layer.attention.softmax().ok_or_else(|| {
            LqlError::Execution(format!(
                "{head}: layer {} is not softmax attention, so it has no heads to read",
                head.layer
            ))
        })?;
        let (count, kind) = match space {
            HeadSpace::Query => (op.num_q_heads, "query"),
            HeadSpace::Kv => (op.num_kv_heads, "KV"),
        };
        if head.head >= count {
            return Err(LqlError::Execution(format!(
                "{head}: layer {} has {count} {kind} heads (0-{})",
                head.layer,
                count.saturating_sub(1)
            )));
        }
        Ok(())
    }

    /// `id` as a reader sees it: its text quoted, or `#id` without a tokenizer.
    pub(super) fn label(&self, id: u32) -> String {
        match self.tokenizer.and_then(|t| t.decode(&[id], false).ok()) {
            Some(text) => format!("{text:?}"),
            None => format!("#{id}"),
        }
    }

    /// The id's decoded text, unquoted; `None` without a tokenizer.
    pub(super) fn decoded(&self, id: u32) -> Option<String> {
        self.tokenizer.and_then(|t| t.decode(&[id], false).ok())
    }

    /// `{"id", "token"}` for a JSON record: the token's decoded text, or null without a tokenizer.
    pub(super) fn token_json(&self, id: u32) -> serde_json::Value {
        serde_json::json!({ "id": id, "token": self.decoded(id) })
    }

    /// `{"name", "ids", "tokens"}` for a JSON record.
    pub(super) fn prompt_json(
        &self,
        prompt: &crate::ast::Prompt,
        ids: &[u32],
    ) -> serde_json::Value {
        let name = match prompt {
            crate::ast::Prompt::Named(name) => Some(name.as_str()),
            _ => None,
        };
        let tokens: Vec<Option<String>> = ids.iter().map(|&id| self.decoded(id)).collect();
        serde_json::json!({ "name": name, "ids": ids, "tokens": tokens })
    }

    /// A sequence of ids as text, or as ids without a tokenizer.
    pub(super) fn text(&self, ids: &[u32]) -> String {
        match self.tokenizer.and_then(|t| t.decode(ids, false).ok()) {
            Some(text) => format!("{text:?}"),
            None => {
                let ids: Vec<String> = ids.iter().map(u32::to_string).collect();
                format!("ids {}", ids.join(","))
            }
        }
    }

    /// The single id `text` encodes to with no special tokens, for `PROBE`.
    pub(super) fn single_token(&self, text: &str) -> Result<u32, LqlError> {
        let tokenizer = self.tokenizer.ok_or_else(|| {
            LqlError::Execution(
                "PROBE needs a tokenizer and this container carries no tokenizer.json".into(),
            )
        })?;
        let ids = tokenizer
            .encode(text, false)
            .map_err(|e| LqlError::exec("tokenize", e))?
            .get_ids()
            .to_vec();
        match ids.as_slice() {
            [id] => Ok(*id),
            _ => Err(LqlError::Execution(format!(
                "PROBE {text:?} encodes to {} tokens ({ids:?}); a probe is exactly one token",
                ids.len()
            ))),
        }
    }
}

/// Refuse a position outside a prompt of `len` tokens.
pub(super) fn check_position(position: usize, len: usize) -> Result<(), LqlError> {
    if position >= len {
        return Err(LqlError::Execution(format!(
            "position {position} is outside the prompt (positions 0-{})",
            len - 1
        )));
    }
    Ok(())
}
