//! The attention statements' operands: prompts by name, heads, cache-row
//! edits and `INFER`'s analysis clauses. See `docs/attention-statements.md`.

/// A prompt as a statement gives it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Prompt {
    /// `"<text>"`, encoded as `INFER` encodes it.
    Text(String),
    /// `TOKENS (<id>, …)`.
    Tokens(Vec<u32>),
    /// A name `LET` bound.
    Named(String),
}

impl Prompt {
    /// The literal text, when the statement wrote one.
    pub fn text(&self) -> Option<&str> {
        match self {
            Prompt::Text(text) => Some(text),
            Prompt::Tokens(_) | Prompt::Named(_) => None,
        }
    }
}

impl From<&str> for Prompt {
    fn from(text: &str) -> Self {
        Prompt::Text(text.to_string())
    }
}

/// What `LET <name> = …` binds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PromptSource {
    Text(String),
    Tokens(Vec<u32>),
    /// `TOKENS FROM "<file>"`: ids separated by commas or whitespace, read when the statement runs.
    TokensFile(String),
}

/// `L<layer>H<head>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct HeadRef {
    pub layer: usize,
    pub head: usize,
}

impl HeadRef {
    /// `L5H5` (either case), or `None`.
    pub fn parse(word: &str) -> Option<Self> {
        let rest = word.strip_prefix(['L', 'l'])?;
        let at = rest.find(['H', 'h'])?;
        let (layer, head) = (&rest[..at], &rest[at + 1..]);
        let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
        if !digits(layer) || !digits(head) {
            return None;
        }
        Some(Self {
            layer: layer.parse().ok()?,
            head: head.parse().ok()?,
        })
    }
}

impl std::fmt::Display for HeadRef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "L{}H{}", self.layer, self.head)
    }
}

/// Which cached row: what a source position supplies, or how it is found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowKind {
    Values,
    Keys,
}

impl RowKind {
    /// The keyword, as written.
    pub fn word(self) -> &'static str {
        match self {
            RowKind::Values => "VALUES",
            RowKind::Keys => "KEYS",
        }
    }
}

/// `{VALUES | KEYS} <capture> [HEAD … | HEADS (…)] [AT POSITION … | AT POSITIONS (…)]`: replace cached rows
/// with a capture's.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RowEdit {
    pub kind: RowKind,
    pub capture: String,
    /// Only these KV heads of the capture; every head it holds when empty.
    pub heads: Vec<HeadRef>,
    /// Where the rows go; where each was captured when empty.
    pub positions: Vec<usize>,
}

/// `WATCH <head> [TOP <n>]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Watch {
    pub head: HeadRef,
    pub top: Option<u32>,
}

/// `INFER`'s analysis clauses. Any of them makes `INFER` step the prompt through the decode session.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct InferAnalysis {
    /// `PROBE ("<token>", …)`: tokens whose probability is reported.
    pub probes: Vec<String>,
    pub watch: Option<Watch>,
    /// `WITH <edit>, …`.
    pub edits: Vec<RowEdit>,
}

impl InferAnalysis {
    pub fn is_empty(&self) -> bool {
        self.probes.is_empty() && self.watch.is_none() && self.edits.is_empty()
    }
}
