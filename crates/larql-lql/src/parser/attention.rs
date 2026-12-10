//! The attention statements (`docs/attention-statements.md`): `LET`, `ATTENTION`, `INDUCTION`, `CAPTURE
//! {VALUES | KEYS}`, `EXPORT CAPTURE`, `IMPORT CAPTURE`, and the prompt, head and `WITH` forms `INFER` shares.
//!
//! Every new word (`LET`, `TOKENS`, `HEAD`, `HEADS`, `POSITION`, `KEYS`, `AS`, `PROBE`, `WATCH`, `INDUCTION`,
//! `IMPORT`, `PROMPTS`, `CAPTURES`) is read in its position, not reserved, so no existing identifier changes
//! meaning. A head is one word, `L<layer>H<head>`.

use super::{ParseError, Parser};
use crate::ast::{
    EdgeEdit, EdgeRuleRef, EdgeSourceRef, EdgeThen, Edit, HeadRef, OutputEdit, Prompt,
    PromptSource, ResidualEdit, RowEdit, RowKind, Statement, Watch, ZeroEdit,
};
use crate::lexer::{Keyword, Token};

/// Whether `token` is the word `word`.
pub(super) fn is_word(token: &Token, word: &str) -> bool {
    matches!(token, Token::Ident(s) if s.eq_ignore_ascii_case(word))
}

/// Words that begin a prompt form or a clause, so they cannot name a prompt or a capture.
const RESERVED_NAMES: &[&str] = &[
    "TOKENS", "HEAD", "HEADS", "AS", "PROBE", "WATCH", "KEYS", "ZERO", "SITES",
];

impl Parser {
    /// A prompt: `"<text>"`, `TOKENS (<id>, …)` or a name.
    pub(crate) fn parse_prompt(&mut self, after: &str, topic: &str) -> Result<Prompt, ParseError> {
        match self.peek() {
            Token::StringLit(text) => {
                self.advance();
                Ok(Prompt::Text(text))
            }
            ref t if is_word(t, "TOKENS") => {
                self.advance();
                Ok(Prompt::Tokens(self.parse_id_list()?))
            }
            Token::Ident(name) if HeadRef::parse(&name).is_none() => {
                self.advance();
                Ok(Prompt::Named(name))
            }
            _ => Err(self.expected_one_of(
                after,
                &["\"<text>\"", "TOKENS (<id>, ...)", "a prompt name"],
                topic,
            )),
        }
    }

    /// After `SCORE`: `[TARGETS (<id>, …)]`.
    pub(super) fn parse_score(&mut self) -> Result<crate::ast::Score, ParseError> {
        if !is_word(&self.peek(), "TARGETS") {
            return Ok(crate::ast::Score::default());
        }
        self.advance();
        Ok(crate::ast::Score {
            targets: self.parse_id_list()?,
        })
    }

    /// `(<id>, …)`: token ids.
    pub(super) fn parse_id_list(&mut self) -> Result<Vec<u32>, ParseError> {
        self.expect_token(&Token::LParen)?;
        let mut ids = vec![self.expect_u32()?];
        while self.check_comma() {
            self.advance();
            ids.push(self.expect_u32()?);
        }
        self.expect_token(&Token::RParen)?;
        Ok(ids)
    }

    /// A name for a prompt or a capture.
    pub(super) fn parse_name(&mut self, after: &str, topic: &str) -> Result<String, ParseError> {
        match self.peek() {
            Token::Ident(name)
                if HeadRef::parse(&name).is_none()
                    && !RESERVED_NAMES.iter().any(|w| w.eq_ignore_ascii_case(&name)) =>
            {
                self.advance();
                Ok(name)
            }
            _ => Err(self.expected_one_of(after, &["a name"], topic)),
        }
    }

    /// One head, `L<layer>H<head>`.
    pub(super) fn parse_head(&mut self, topic: &str) -> Result<HeadRef, ParseError> {
        let found = self.found();
        if let Token::Ident(word) = self.peek() {
            if let Some(head) = HeadRef::parse(&word) {
                self.advance();
                return Ok(head);
            }
        }
        Err(ParseError(format!(
            "expected a head such as L5H5 (layer 5, head 5), got {found}. Run HELP {topic}; for the syntax."
        )))
    }

    /// `HEAD <h>` or `HEADS (<h>, …)`, when the next word is one of them.
    pub(super) fn parse_heads(&mut self, topic: &str) -> Result<Option<Vec<HeadRef>>, ParseError> {
        if is_word(&self.peek(), "HEAD") {
            self.advance();
            return Ok(Some(vec![self.parse_head(topic)?]));
        }
        if !is_word(&self.peek(), "HEADS") {
            return Ok(None);
        }
        self.advance();
        self.expect_token(&Token::LParen)?;
        let mut heads = vec![self.parse_head(topic)?];
        while self.check_comma() {
            self.advance();
            heads.push(self.parse_head(topic)?);
        }
        self.expect_token(&Token::RParen)?;
        Ok(Some(heads))
    }

    /// `AT POSITION <n>` or `AT POSITIONS (<n>, …)`, when the next word is `AT`.
    pub(super) fn parse_at_positions(
        &mut self,
        topic: &str,
    ) -> Result<Option<Vec<usize>>, ParseError> {
        if !self.check_keyword(Keyword::At) {
            return Ok(None);
        }
        self.advance();
        if is_word(&self.peek(), "POSITION") {
            self.advance();
            return Ok(Some(vec![self.expect_u32()? as usize]));
        }
        if self.check_keyword(Keyword::Positions) {
            self.advance();
            return Ok(Some(self.parse_column_list()?));
        }
        Err(self.expected_one_of("AT", &["POSITION", "POSITIONS"], topic))
    }

    /// `WITH <edit>, …`, the `WITH` already consumed.
    pub(crate) fn parse_edits(&mut self, topic: &str) -> Result<Vec<Edit>, ParseError> {
        let mut edits = vec![self.parse_edit(topic)?];
        while self.check_comma() {
            self.advance();
            edits.push(self.parse_edit(topic)?);
        }
        Ok(edits)
    }

    /// One edit: `{VALUES | KEYS | OUTPUT} <capture> …` or `ZERO {HEAD … | HEADS (…)} …`.
    fn parse_edit(&mut self, topic: &str) -> Result<Edit, ParseError> {
        if is_word(&self.peek(), "ZERO") {
            self.advance();
            let (heads, positions) = self.parse_heads_and_positions(topic)?;
            if heads.is_empty() {
                return Err(self.expected_one_of("ZERO", &["HEAD", "HEADS"], topic));
            }
            return Ok(Edit::Zero(ZeroEdit { heads, positions }));
        }
        if is_word(&self.peek(), "SITE") {
            return Ok(Edit::Site(self.parse_site_edit(topic)?));
        }
        if is_word(&self.peek(), "EDGE") {
            self.advance();
            return Ok(Edit::Edge(self.parse_edge_edit(topic)?));
        }
        if is_word(&self.peek(), "RESIDUAL") {
            self.advance();
            let capture = self.parse_name("RESIDUAL", topic)?;
            let mut layers = Vec::new();
            let mut positions = Vec::new();
            loop {
                if let Some(l) = self.parse_layer_list()? {
                    layers = l;
                } else if let Some(p) = self.parse_at_positions(topic)? {
                    positions = p;
                } else {
                    break;
                }
            }
            return Ok(Edit::Residual(ResidualEdit {
                capture,
                layers,
                positions,
            }));
        }
        if self.check_keyword(Keyword::Output) {
            self.advance();
            let capture = self.parse_name("OUTPUT", topic)?;
            let (heads, positions) = self.parse_heads_and_positions(topic)?;
            return Ok(Edit::Output(OutputEdit {
                capture,
                heads,
                positions,
            }));
        }
        let kind = self.parse_row_kind().ok_or_else(|| {
            self.expected_one_of(
                "WITH",
                &[
                    "VALUES", "KEYS", "OUTPUT", "ZERO", "RESIDUAL", "SITE", "EDGE",
                ],
                topic,
            )
        })?;
        let capture = self.parse_name(kind.word(), topic)?;
        let (heads, positions) = self.parse_heads_and_positions(topic)?;
        Ok(Edit::Rows(RowEdit {
            kind,
            capture,
            heads,
            positions,
        }))
    }

    /// `EDGE`'s body, the word consumed: the heads, then `OFFSET <k>`, `POSITION <n>` (weight one) or
    /// `SOURCES (<source> <weight>, …)`.
    fn parse_edge_edit(&mut self, topic: &str) -> Result<EdgeEdit, ParseError> {
        let heads = self
            .parse_heads(topic)?
            .ok_or_else(|| self.expected_one_of("EDGE", &["HEAD", "HEADS"], topic))?;
        let named: Vec<String> = heads.iter().map(HeadRef::to_string).collect();
        let sources = self.parse_edge_sources(&format!("EDGE {}", named.join(", ")), topic)?;
        let mut rules = Vec::new();
        while is_word(&self.peek(), "WHEN") {
            self.advance();
            rules.push(self.parse_edge_rule(topic)?);
        }
        Ok(EdgeEdit {
            heads,
            sources,
            rules,
        })
    }

    /// `OFFSET <k>` or `POSITION <n>` (weight one), or `SOURCES (<source> <weight>, …)`.
    fn parse_edge_sources(
        &mut self,
        after: &str,
        topic: &str,
    ) -> Result<Vec<(EdgeSourceRef, f32)>, ParseError> {
        if !is_word(&self.peek(), "SOURCES") {
            return Ok(vec![(self.parse_edge_source(after, true, topic)?, 1.0)]);
        }
        self.advance();
        self.expect_token(&Token::LParen)?;
        let mut sources = vec![self.parse_edge_source_weighted("SOURCES (", topic)?];
        while self.check_comma() {
            self.advance();
            sources.push(self.parse_edge_source_weighted("SOURCES (…,", topic)?);
        }
        self.expect_token(&Token::RParen)?;
        Ok(sources)
    }

    /// A rule's body, `WHEN` consumed: `TOKEN AT OFFSET <k> IN (<id>, …) THEN {DENSE | <sources>}`.
    fn parse_edge_rule(&mut self, topic: &str) -> Result<EdgeRuleRef, ParseError> {
        if !is_word(&self.peek(), "TOKEN") {
            return Err(self.expected_one_of("WHEN", &["TOKEN"], topic));
        }
        self.advance();
        if !self.check_keyword(Keyword::At) {
            return Err(self.expected_one_of("WHEN TOKEN", &["AT"], topic));
        }
        self.advance();
        if !is_word(&self.peek(), "OFFSET") {
            return Err(self.expected_one_of("WHEN TOKEN AT", &["OFFSET"], topic));
        }
        self.advance();
        let offset = self.expect_u32()? as usize;
        let after = format!("WHEN TOKEN AT OFFSET {offset}");
        if !self.check_keyword(Keyword::In) {
            return Err(self.expected_one_of(&after, &["IN"], topic));
        }
        self.advance();
        let tokens = self.parse_id_list()?;
        let after = format!("{after} IN (…)");
        if !is_word(&self.peek(), "THEN") {
            return Err(self.expected_one_of(&after, &["THEN"], topic));
        }
        self.advance();
        let then = if self.check_keyword(Keyword::Dense) {
            self.advance();
            EdgeThen::Dense
        } else if is_word(&self.peek(), "OFFSET")
            || is_word(&self.peek(), "POSITION")
            || is_word(&self.peek(), "SOURCES")
        {
            EdgeThen::Sources(self.parse_edge_sources("THEN", topic)?)
        } else {
            return Err(self.expected_one_of(
                "THEN",
                &["DENSE", "OFFSET", "POSITION", "SOURCES"],
                topic,
            ));
        };
        Ok(EdgeRuleRef {
            offset,
            tokens,
            then,
        })
    }

    fn parse_edge_source_weighted(
        &mut self,
        after: &str,
        topic: &str,
    ) -> Result<(EdgeSourceRef, f32), ParseError> {
        let source = self.parse_edge_source(after, false, topic)?;
        let named = match source {
            EdgeSourceRef::Offset(k) => format!("OFFSET {k}"),
            EdgeSourceRef::Position(n) => format!("POSITION {n}"),
        };
        if !matches!(self.peek(), Token::NumberLit(_) | Token::IntegerLit(_)) {
            return Err(self.expected_one_of(&named, &["a weight such as 0.5"], topic));
        }
        Ok((source, self.expect_f32()?))
    }

    /// `OFFSET <k>` or `POSITION <n>`; `SOURCES` is offered too where it may start the list.
    fn parse_edge_source(
        &mut self,
        after: &str,
        or_list: bool,
        topic: &str,
    ) -> Result<EdgeSourceRef, ParseError> {
        if is_word(&self.peek(), "OFFSET") {
            self.advance();
            return Ok(EdgeSourceRef::Offset(self.expect_u32()? as usize));
        }
        if is_word(&self.peek(), "POSITION") {
            self.advance();
            return Ok(EdgeSourceRef::Position(self.expect_u32()? as usize));
        }
        let options: &[&str] = if or_list {
            &["OFFSET", "POSITION", "SOURCES"]
        } else {
            &["OFFSET", "POSITION"]
        };
        Err(self.expected_one_of(after, options, topic))
    }

    /// `[HEAD … | HEADS (…)]` and `[AT POSITION … | AT POSITIONS (…)]`, in either order; empty when absent.
    fn parse_heads_and_positions(
        &mut self,
        topic: &str,
    ) -> Result<(Vec<HeadRef>, Vec<usize>), ParseError> {
        let mut heads = Vec::new();
        let mut positions = Vec::new();
        loop {
            if let Some(h) = self.parse_heads(topic)? {
                heads = h;
            } else if let Some(p) = self.parse_at_positions(topic)? {
                positions = p;
            } else {
                break;
            }
        }
        Ok((heads, positions))
    }

    /// `VALUES` or `KEYS`, consumed when present.
    fn parse_row_kind(&mut self) -> Option<RowKind> {
        let kind = if self.check_keyword(Keyword::Values) {
            RowKind::Values
        } else if is_word(&self.peek(), "KEYS") {
            RowKind::Keys
        } else {
            return None;
        };
        self.advance();
        Some(kind)
    }

    /// `LET <name> = "<text>" | TOKENS (<id>, …) | TOKENS FROM "<file>"`.
    pub(crate) fn parse_let(&mut self) -> Result<Statement, ParseError> {
        const TOPIC: &str = "LET";
        self.expect_ident_eq(TOPIC)?;
        let name = self.parse_name(TOPIC, TOPIC)?;
        if !matches!(self.peek(), Token::Eq) {
            return Err(self.expected_one_of(&format!("LET {name}"), &["="], TOPIC));
        }
        self.advance();
        let source = match self.peek() {
            Token::StringLit(text) => {
                self.advance();
                PromptSource::Text(text)
            }
            ref t if is_word(t, "TOKENS") => {
                self.advance();
                if self.check_keyword(Keyword::From) {
                    self.advance();
                    PromptSource::TokensFile(self.expect_string()?)
                } else if matches!(self.peek(), Token::LParen) {
                    PromptSource::Tokens(self.parse_id_list()?)
                } else {
                    return Err(self.expected_one_of("TOKENS", &["(<id>, ...)", "FROM"], TOPIC));
                }
            }
            _ => {
                return Err(self.expected_one_of("=", &["\"<text>\"", "TOKENS"], TOPIC));
            }
        };
        self.eat_semicolon();
        Ok(Statement::Let { name, source })
    }

    /// `ATTENTION <prompt> {HEAD <h> | HEADS (…)} [AT POSITION <n>] [TOP <n>] [WITH <edit>, …]`.
    pub(crate) fn parse_attention(&mut self) -> Result<Statement, ParseError> {
        const TOPIC: &str = "ATTENTION";
        self.expect_keyword(Keyword::Attention)?;
        let prompt = self.parse_prompt(TOPIC, TOPIC)?;
        let heads = self
            .parse_heads(TOPIC)?
            .ok_or_else(|| self.expected_one_of("ATTENTION <prompt>", &["HEAD", "HEADS"], TOPIC))?;
        let mut position = None;
        let mut top = None;
        let mut edits = Vec::new();
        loop {
            if let Some(at) = self.parse_at_positions(TOPIC)? {
                if at.len() != 1 {
                    return Err(ParseError(format!(
                        "ATTENTION reads one position: write AT POSITION <n>. Run HELP {TOPIC}; for the syntax."
                    )));
                }
                position = Some(at[0]);
            } else if self.check_keyword(Keyword::Top) {
                self.advance();
                top = Some(self.expect_u32()?);
            } else if self.check_keyword(Keyword::With) {
                self.advance();
                edits = self.parse_edits(TOPIC)?;
            } else {
                break;
            }
        }
        self.eat_semicolon();
        Ok(Statement::Attention {
            prompt,
            heads,
            position,
            top,
            edits,
        })
    }

    /// `INDUCTION <prompt> [TOP <n>]`.
    pub(crate) fn parse_induction(&mut self) -> Result<Statement, ParseError> {
        const TOPIC: &str = "INDUCTION";
        self.expect_ident_eq(TOPIC)?;
        let prompt = self.parse_prompt(TOPIC, TOPIC)?;
        let top = if self.check_keyword(Keyword::Top) {
            self.advance();
            Some(self.expect_u32()?)
        } else {
            None
        };
        self.eat_semicolon();
        Ok(Statement::Induction { prompt, top })
    }

    /// `CAPTURE {VALUES | KEYS} FROM <prompt> AT … {HEAD … | HEADS (…)} AS <name>`, the `CAPTURE` consumed and
    /// the row kind next.
    pub(crate) fn parse_capture_rows(&mut self) -> Result<Option<Statement>, ParseError> {
        if is_word(&self.peek(), "HEAD") {
            return self.parse_capture_head_output().map(Some);
        }
        const TOPIC: &str = "CAPTURE VALUES";
        let Some(kind) = self.parse_row_kind() else {
            return Ok(None);
        };
        let after = format!("CAPTURE {}", kind.word());
        let (prompt, positions, heads, name) = self.parse_capture_body(&after, TOPIC)?;
        Ok(Some(Statement::CaptureRows {
            kind,
            prompt,
            positions,
            heads,
            name,
        }))
    }

    /// `CAPTURE HEAD OUTPUT FROM <prompt> AT … {HEAD … | HEADS (…)} AS <name>`, the `CAPTURE` consumed.
    fn parse_capture_head_output(&mut self) -> Result<Statement, ParseError> {
        const TOPIC: &str = "CAPTURE HEAD OUTPUT";
        self.advance();
        if !self.check_keyword(Keyword::Output) {
            return Err(self.expected_one_of("CAPTURE HEAD", &["OUTPUT"], TOPIC));
        }
        self.advance();
        let (prompt, positions, heads, name) = self.parse_capture_body(TOPIC, TOPIC)?;
        Ok(Statement::CaptureHeadOutput {
            prompt,
            positions,
            heads,
            name,
        })
    }

    /// `FROM <prompt> AT … {HEAD … | HEADS (…)} AS <name>`, shared by the named captures.
    fn parse_capture_body(
        &mut self,
        after: &str,
        topic: &str,
    ) -> Result<(Prompt, Vec<usize>, Vec<HeadRef>, String), ParseError> {
        if !self.check_keyword(Keyword::From) {
            return Err(self.expected_one_of(after, &["FROM"], topic));
        }
        self.advance();
        let prompt = self.parse_prompt("FROM", topic)?;
        let mut positions = None;
        let mut heads = None;
        loop {
            if let Some(p) = self.parse_at_positions(topic)? {
                positions = Some(p);
            } else if let Some(h) = self.parse_heads(topic)? {
                heads = Some(h);
            } else {
                break;
            }
        }
        let (Some(positions), Some(heads)) = (positions, heads) else {
            return Err(self.expected_one_of(
                &format!("{after} FROM <prompt>"),
                &["AT POSITION", "HEAD", "HEADS"],
                topic,
            ));
        };
        if !is_word(&self.peek(), "AS") {
            return Err(self.expected_one_of(&format!("{after} ... HEADS"), &["AS"], topic));
        }
        self.advance();
        let name = self.parse_name("AS", topic)?;
        self.eat_semicolon();
        Ok((prompt, positions, heads, name))
    }

    /// `EXPORT CAPTURE <name> TO "<file>"`, the `EXPORT` consumed.
    pub(crate) fn parse_export_capture(&mut self) -> Result<Statement, ParseError> {
        const TOPIC: &str = "EXPORT CAPTURE";
        self.expect_ident_eq("CAPTURE")?;
        let name = self.parse_name(TOPIC, TOPIC)?;
        if !self.check_keyword(Keyword::To) {
            return Err(self.expected_one_of(&format!("{TOPIC} {name}"), &["TO"], TOPIC));
        }
        self.advance();
        let output = self.expect_string()?;
        self.eat_semicolon();
        Ok(Statement::ExportCapture { name, output })
    }

    /// `IMPORT CAPTURE <name> FROM "<file>"`.
    pub(crate) fn parse_import_capture(&mut self) -> Result<Statement, ParseError> {
        const TOPIC: &str = "IMPORT CAPTURE";
        self.expect_ident_eq("IMPORT")?;
        self.expect_words_after("IMPORT", &["CAPTURE"])?;
        let name = self.parse_name(TOPIC, TOPIC)?;
        if !self.check_keyword(Keyword::From) {
            return Err(self.expected_one_of(&format!("{TOPIC} {name}"), &["FROM"], TOPIC));
        }
        self.advance();
        let input = self.expect_string()?;
        self.eat_semicolon();
        Ok(Statement::ImportCapture { name, input })
    }

    /// `PROBE ("<token>", …)`, the `PROBE` consumed.
    pub(crate) fn parse_probes(&mut self) -> Result<Vec<String>, ParseError> {
        self.expect_token(&Token::LParen)?;
        let mut probes = vec![self.expect_string()?];
        while self.check_comma() {
            self.advance();
            probes.push(self.expect_string()?);
        }
        self.expect_token(&Token::RParen)?;
        Ok(probes)
    }

    /// `WATCH {<h> | (<h>, …)} [TOP <n>] [SOURCE <n>]`, the `WATCH` consumed.
    pub(crate) fn parse_watch(&mut self) -> Result<Watch, ParseError> {
        let heads = if self.peek() == Token::LParen {
            self.advance();
            let mut heads = vec![self.parse_head("INFER")?];
            while self.check_comma() {
                self.advance();
                heads.push(self.parse_head("INFER")?);
            }
            self.expect_token(&Token::RParen)?;
            heads
        } else {
            vec![self.parse_head("INFER")?]
        };
        let mut top = None;
        let mut source = None;
        loop {
            if self.check_keyword(Keyword::Top) {
                self.advance();
                top = Some(self.expect_u32()?);
            } else if is_word(&self.peek(), "SOURCE") {
                self.advance();
                source = Some(self.expect_u32()? as usize);
            } else {
                break;
            }
        }
        Ok(Watch { heads, top, source })
    }
}
