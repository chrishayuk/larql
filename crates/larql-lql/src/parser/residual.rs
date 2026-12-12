//! The residual-stream statements (`docs/residual-statements.md`): `PREVIOUS TOKEN` and `COMPARE RESIDUAL`.
//! `PREVIOUS`, `TOKEN`, `RESIDUAL` and `SITES` are read in their position, not reserved.

use super::attention::is_word;
use super::{ParseError, Parser};
use crate::ast::{CaptureSite, CarrierSite, LayerSelection, ResidualSite, Statement};
use crate::lexer::{Keyword, Token};

impl Parser {
    /// `PREVIOUS TOKEN <prompt> [AT POSITION <n>] [TOP <n>]`.
    pub(crate) fn parse_previous_token(&mut self) -> Result<Statement, ParseError> {
        const TOPIC: &str = "PREVIOUS TOKEN";
        self.expect_ident_eq("PREVIOUS")?;
        self.expect_words_after("PREVIOUS", &["TOKEN"])?;
        let prompt = self.parse_prompt(TOPIC, TOPIC)?;
        let mut position = None;
        let mut top = None;
        loop {
            if let Some(at) = self.parse_at_positions(TOPIC)? {
                position = Some(self.one_position(&at, TOPIC)?);
            } else if self.check_keyword(Keyword::Top) {
                self.advance();
                top = Some(self.expect_u32()?);
            } else {
                break;
            }
        }
        self.eat_semicolon();
        Ok(Statement::PreviousToken {
            prompt,
            position,
            top,
        })
    }

    /// `COMPARE RESIDUAL <a>, <b> [AT POSITION <n> | AT POSITIONS (<p>, <q>)] [LAYERS ALL | LAYERS (…)]
    /// [SITES (<site>, …)]`.
    pub(crate) fn parse_compare_residual(&mut self) -> Result<Statement, ParseError> {
        const TOPIC: &str = "COMPARE RESIDUAL";
        self.expect_keyword(Keyword::Compare)?;
        if !is_word(&self.peek(), "RESIDUAL") {
            return Err(self.expected_one_of("COMPARE", &["RESIDUAL"], TOPIC));
        }
        self.advance();
        let a = self.parse_prompt(TOPIC, TOPIC)?;
        if !self.check_comma() {
            return Err(self.expected_one_of(&format!("{TOPIC} <a>"), &[", <b>"], TOPIC));
        }
        self.advance();
        let b = self.parse_prompt(",", TOPIC)?;
        let mut positions = None;
        let mut layers = LayerSelection::All;
        let mut sites = Vec::new();
        let mut heads = Vec::new();
        loop {
            if let Some(at) = self.parse_at_positions(TOPIC)? {
                positions = Some(match at.as_slice() {
                    [p] => (*p, *p),
                    [p, q] => (*p, *q),
                    _ => {
                        return Err(ParseError(format!(
                            "{TOPIC} reads one position in each prompt: AT POSITION <n> or AT POSITIONS (<p>, <q>). \
                             Run HELP {TOPIC}; for the syntax."
                        )))
                    }
                });
            } else if self.check_keyword(Keyword::Layers) {
                self.advance();
                layers = if self.check_keyword(Keyword::All) {
                    self.advance();
                    LayerSelection::All
                } else {
                    LayerSelection::List(self.parse_column_list()?)
                };
            } else if is_word(&self.peek(), "SITES") {
                self.advance();
                sites = self.parse_residual_sites(TOPIC)?;
            } else if let Some(h) = self.parse_heads(TOPIC)? {
                heads = h;
            } else {
                break;
            }
        }
        if !heads.is_empty() && !sites.contains(&ResidualSite::AttentionHeadWrite) {
            return Err(ParseError(format!(
                "HEADS chooses the heads attention.head_write reads; add it to SITES. Run HELP {TOPIC}; for \
                 the syntax."
            )));
        }
        self.eat_semicolon();
        Ok(Statement::CompareResidual {
            a,
            b,
            positions,
            layers,
            sites,
            heads,
        })
    }

    /// `LENS <prompt> [AT POSITION <n>] [LAYERS ALL | LAYERS (…)] [PROBE (…)] [TOP <k>]`.
    pub(crate) fn parse_lens(&mut self) -> Result<Statement, ParseError> {
        const TOPIC: &str = "LENS";
        self.expect_ident_eq("LENS")?;
        let prompt = self.parse_prompt(TOPIC, TOPIC)?;
        let mut position = None;
        let mut layers = LayerSelection::All;
        let mut probes = Vec::new();
        let mut top = None;
        loop {
            if let Some(at) = self.parse_at_positions(TOPIC)? {
                position = Some(self.one_position(&at, TOPIC)?);
            } else if self.check_keyword(Keyword::Layers) {
                self.advance();
                layers = if self.check_keyword(Keyword::All) {
                    self.advance();
                    LayerSelection::All
                } else {
                    LayerSelection::List(self.parse_column_list()?)
                };
            } else if is_word(&self.peek(), "PROBE") {
                self.advance();
                probes = self.parse_probes()?;
            } else if self.check_keyword(Keyword::Top) {
                self.advance();
                top = Some(self.expect_u32()?);
            } else {
                break;
            }
        }
        self.eat_semicolon();
        Ok(Statement::Lens {
            prompt,
            position,
            layers,
            probes,
            top,
        })
    }

    /// `CAPTURE {RESIDUAL | POST_ATTENTION} FROM <prompt> {AT POSITION … | AT POSITIONS (…)}
    /// {LAYER <n> | LAYERS (…)} AS <name>`, the site read and `FROM` next.
    pub(crate) fn parse_capture_residual(
        &mut self,
        site: CaptureSite,
    ) -> Result<Statement, ParseError> {
        const TOPIC: &str = "CAPTURE RESIDUAL";
        let site = match site {
            CaptureSite::Residual => CarrierSite::Residual,
            CaptureSite::PostAttention => CarrierSite::PostAttention,
            other => {
                return Err(ParseError(format!(
                    "CAPTURE {} FROM ... AS keeps a residual by name, so its site is residual or \
                     post_attention; write CAPTURE {} ... TO \"<file>.npy\" to write this site to a file. \
                     Run HELP {TOPIC}; for the syntax.",
                    other.name(),
                    other.name()
                )))
            }
        };
        self.advance();
        let prompt = self.parse_prompt("FROM", TOPIC)?;
        let mut positions = None;
        let mut layers = None;
        loop {
            if let Some(p) = self.parse_at_positions(TOPIC)? {
                positions = Some(p);
            } else if let Some(l) = self.parse_layer_list()? {
                layers = Some(l);
            } else {
                break;
            }
        }
        let (Some(positions), Some(layers)) = (positions, layers) else {
            return Err(self.expected_one_of(
                &format!("CAPTURE {} FROM <prompt>", site.name()),
                &["AT POSITION", "LAYER", "LAYERS"],
                TOPIC,
            ));
        };
        if !is_word(&self.peek(), "AS") {
            return Err(self.expected_one_of(
                &format!("CAPTURE {} ... LAYERS", site.name()),
                &["AS"],
                TOPIC,
            ));
        }
        self.advance();
        let name = self.parse_name("AS", TOPIC)?;
        self.eat_semicolon();
        Ok(Statement::CaptureResidual {
            site,
            prompt,
            positions,
            layers,
            name,
        })
    }

    /// `LAYER <n>` or `LAYERS (<n>, …)`, when the next word is one of them.
    pub(super) fn parse_layer_list(&mut self) -> Result<Option<Vec<usize>>, ParseError> {
        if self.check_keyword(Keyword::Layer) {
            self.advance();
            return Ok(Some(vec![self.expect_u32()? as usize]));
        }
        if self.check_keyword(Keyword::Layers) {
            self.advance();
            return Ok(Some(self.parse_column_list()?));
        }
        Ok(None)
    }

    /// `(<site>, …)`.
    fn parse_residual_sites(&mut self, topic: &str) -> Result<Vec<ResidualSite>, ParseError> {
        self.expect_token(&Token::LParen)?;
        let mut sites = vec![self.parse_residual_site(topic)?];
        while self.check_comma() {
            self.advance();
            sites.push(self.parse_residual_site(topic)?);
        }
        self.expect_token(&Token::RParen)?;
        Ok(sites)
    }

    /// One site name; a dotted name (`attention.write`) arrives as one identifier or as `a . b`.
    fn parse_residual_site(&mut self, topic: &str) -> Result<ResidualSite, ParseError> {
        let found = self.found();
        let mut word = match self.peek() {
            Token::Ident(word) => word,
            Token::Keyword(keyword) => keyword.as_field_name().to_string(),
            _ => return Err(self.unknown_residual_site(&found, topic)),
        };
        self.advance();
        if matches!(self.peek(), Token::Dot) {
            self.advance();
            match self.peek() {
                Token::Ident(rest) => word = format!("{word}.{rest}"),
                Token::Keyword(keyword) => word = format!("{word}.{}", keyword.as_field_name()),
                _ => return Err(self.unknown_residual_site(&found, topic)),
            }
            self.advance();
        }
        ResidualSite::from_name(&word).ok_or_else(|| self.unknown_residual_site(&word, topic))
    }

    fn unknown_residual_site(&self, found: &str, topic: &str) -> ParseError {
        let sites: Vec<&str> = ResidualSite::ALL.iter().map(|s| s.name()).collect();
        ParseError(format!(
            "SITES expected a site ({}), got {found}. Run HELP {topic}; for the syntax.",
            sites.join(", ")
        ))
    }

    /// The one position of an `AT` clause that reads one.
    fn one_position(&self, at: &[usize], topic: &str) -> Result<usize, ParseError> {
        match at {
            [position] => Ok(*position),
            _ => Err(ParseError(format!(
                "{topic} reads one position: write AT POSITION <n>. Run HELP {topic}; for the syntax."
            ))),
        }
    }
}
