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

/// `OUTPUT <capture> [HEAD … | HEADS (…)] [AT POSITION … | AT POSITIONS (…)]`: replace query heads' mixed
/// values (`ctx_h`) with a head-output capture's.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutputEdit {
    pub capture: String,
    /// Only these query heads of the capture; every head it holds when empty.
    pub heads: Vec<HeadRef>,
    /// Where the outputs go; where each was captured when empty.
    pub positions: Vec<usize>,
}

/// `ZERO {HEAD … | HEADS (…)} [AT POSITION … | AT POSITIONS (…)]`: zero query heads' mixed values.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZeroEdit {
    pub heads: Vec<HeadRef>,
    /// Where; every position the run steps when empty.
    pub positions: Vec<usize>,
}

/// Where a fixed edge reads, at query position `p`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EdgeSourceRef {
    /// `OFFSET <k>`: position `p − k`.
    Offset(usize),
    /// `POSITION <n>`: an absolute position.
    Position(usize),
}

/// `EDGE {HEAD … | HEADS (…)} {OFFSET <k> | POSITION <n> | SOURCES (<source> <weight>, …)}`: execute query
/// heads as fixed edges (GRAPH-EDGE-1) — their mixed value is the weighted sum of their own value rows at the
/// declared sources, and their query rows, scores and (when a whole KV group is edged) key rows are not computed.
#[derive(Debug, Clone, PartialEq)]
pub struct EdgeEdit {
    pub heads: Vec<HeadRef>,
    /// Each source with its weight; the weights sum to one.
    pub sources: Vec<(EdgeSourceRef, f32)>,
    /// `WHEN …` rules, tried in order before `sources`.
    pub rules: Vec<EdgeRuleRef>,
}

/// What a matching `WHEN` makes an edged head do.
#[derive(Debug, Clone, PartialEq)]
pub enum EdgeThen {
    /// `THEN DENSE`: run the head's own attention at this position.
    Dense,
    /// `THEN OFFSET … | POSITION … | SOURCES (…)`.
    Sources(Vec<(EdgeSourceRef, f32)>),
}

/// `WHEN TOKEN AT OFFSET <k> IN (<id>, …) THEN …`: a conditional edge's rule over the token that entered
/// position `p − k`. The ids are data; nothing in the engine knows what they mean.
#[derive(Debug, Clone, PartialEq)]
pub struct EdgeRuleRef {
    pub offset: usize,
    pub tokens: Vec<u32>,
    pub then: EdgeThen,
}

/// `RESIDUAL <capture> [LAYER <n> | LAYERS (…)] [AT POSITION … | AT POSITIONS (…)]`: replace the residual
/// stream at one position as it leaves one site of one layer, with a residual capture's.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResidualEdit {
    pub capture: String,
    /// Only these layers of the capture; every layer it holds when empty. More than one layer is a sweep:
    /// one run per layer.
    pub layers: Vec<usize>,
    /// Where the residual goes; where it was captured when empty.
    pub positions: Vec<usize>,
}

/// One edit of a `WITH` list.
#[derive(Debug, Clone, PartialEq)]
pub enum Edit {
    /// `VALUES` / `KEYS`: cached rows.
    Rows(RowEdit),
    /// `OUTPUT`: heads' mixed values, from a capture.
    Output(OutputEdit),
    /// `ZERO`: heads' mixed values, zeroed.
    Zero(ZeroEdit),
    /// `EDGE`: heads executed as fixed positional edges.
    Edge(EdgeEdit),
    /// `RESIDUAL`: the residual stream at a position, from a capture.
    Residual(ResidualEdit),
    /// `SITE`: a site's input or write, zeroed, routed or replaced by a mean capture.
    Site(super::site::SiteEdit),
}

impl From<RowEdit> for Edit {
    fn from(edit: RowEdit) -> Self {
        Edit::Rows(edit)
    }
}

/// `WATCH {<head> | (<head>, …)} [TOP <n>] [SOURCE <n>]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Watch {
    pub heads: Vec<HeadRef>,
    pub top: Option<u32>,
    /// `SOURCE <n>`: print each head's weight on this position instead of its top sources.
    pub source: Option<usize>,
}

/// `INFER`'s analysis clauses. Any of them makes `INFER` step the prompt through the decode session.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct InferAnalysis {
    /// `PROBE ("<token>", …)`: tokens whose probability is reported.
    pub probes: Vec<String>,
    /// `PROBE TOKENS (<id>, …)`: tokens named by id, for a token no text spells back to.
    pub probe_ids: Vec<u32>,
    pub watch: Option<Watch>,
    /// `WITH <edit>, …`.
    pub edits: Vec<Edit>,
    /// `SCORE [TARGETS (<id>, …)]`: score each position on a target token, teacher-forced.
    pub score: Option<Score>,
}

/// `SCORE [TARGETS (<id>, …)]`: position `d` is scored on `targets[d]`, or on the prompt's own token `d + 1` when
/// `targets` is empty.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Score {
    pub targets: Vec<u32>,
}

impl InferAnalysis {
    pub fn is_empty(&self) -> bool {
        self.probes.is_empty()
            && self.probe_ids.is_empty()
            && self.watch.is_none()
            && self.edits.is_empty()
            && self.score.is_none()
    }
}
