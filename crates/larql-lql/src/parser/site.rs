//! `CAPTURE SITE … MEAN AS` and the `SITE` edit of a `WITH` list (`docs/site-interventions.md`).

use super::attention::is_word;
use super::{ParseError, Parser};
use crate::ast::{SiteEdit, SiteExpr, SiteRef, SiteValue, Statement};
use crate::lexer::{Keyword, Token};

const TOPIC: &str = "CAPTURE SITE";

impl Parser {
    /// `<site>.<point> LAYER <n>`; a dotted name arrives as one identifier or as `a . b`.
    fn parse_site_ref(&mut self) -> Result<SiteRef, ParseError> {
        let found = self.found();
        let mut word = match self.peek() {
            Token::Ident(word) => word,
            Token::Keyword(keyword) => keyword.as_field_name().to_string(),
            _ => return Err(unknown_point(&found)),
        };
        self.advance();
        if matches!(self.peek(), Token::Dot) {
            self.advance();
            match self.peek() {
                Token::Ident(rest) => word = format!("{word}.{rest}"),
                Token::Keyword(keyword) => word = format!("{word}.{}", keyword.as_field_name()),
                _ => return Err(unknown_point(&found)),
            }
            self.advance();
        }
        let (site, point) = SiteRef::parse_name(&word).ok_or_else(|| unknown_point(&word))?;
        if !self.check_keyword(Keyword::Layer) {
            return Err(self.expected_one_of(&word, &["LAYER"], TOPIC));
        }
        self.advance();
        let layer = self.expect_u32()? as usize;
        Ok(SiteRef { site, point, layer })
    }

    /// After `CAPTURE SITE`: `<site>.<point> LAYER <n> FROM (<prompt>, …) MEAN AS <name>`.
    pub(super) fn parse_capture_site_mean(&mut self) -> Result<Statement, ParseError> {
        self.advance();
        let target = self.parse_site_ref()?;
        if !self.check_keyword(Keyword::From) {
            return Err(self.expected_one_of(&target.label(), &["FROM"], TOPIC));
        }
        self.advance();
        self.expect_token(&Token::LParen)?;
        let mut prompts = vec![self.parse_prompt("FROM (", TOPIC)?];
        while self.check_comma() {
            self.advance();
            prompts.push(self.parse_prompt(",", TOPIC)?);
        }
        self.expect_token(&Token::RParen)?;
        if !is_word(&self.peek(), "MEAN") {
            return Err(self.expected_one_of("FROM (...)", &["MEAN"], TOPIC));
        }
        self.advance();
        if !is_word(&self.peek(), "AS") {
            return Err(self.expected_one_of("MEAN", &["AS"], TOPIC));
        }
        self.advance();
        let name = self.parse_name("AS", TOPIC)?;
        self.eat_semicolon();
        Ok(Statement::CaptureSite {
            target,
            prompts,
            name,
        })
    }

    /// After `SITE` in a `WITH` list: `<site>.<point> LAYER <n> [AT …] {ZERO | FROM … | USING <name>}`.
    pub(super) fn parse_site_edit(&mut self, topic: &str) -> Result<SiteEdit, ParseError> {
        self.advance();
        let target = self.parse_site_ref()?;
        let positions = self.parse_at_positions(topic)?.unwrap_or_default();
        let value = if is_word(&self.peek(), "ZERO") {
            self.advance();
            SiteValue::Zero
        } else if self.check_keyword(Keyword::From) {
            self.advance();
            SiteValue::From(self.parse_site_expr()?)
        } else if is_word(&self.peek(), "USING") {
            self.advance();
            SiteValue::Using(self.parse_name("USING", topic)?)
        } else {
            return Err(self.expected_one_of(
                &target.label(),
                &["AT", "ZERO", "FROM", "USING"],
                topic,
            ));
        };
        Ok(SiteEdit {
            target,
            positions,
            value,
        })
    }
}

impl Parser {
    /// `<term> {(+ | -) <term>}`.
    fn parse_site_expr(&mut self) -> Result<SiteExpr, ParseError> {
        let mut terms = vec![self.parse_site_term()?];
        loop {
            match self.peek() {
                Token::Plus => {
                    self.advance();
                    terms.push(self.parse_site_term()?);
                }
                Token::Dash => {
                    self.advance();
                    let term = self.parse_site_term()?;
                    terms.push(SiteExpr::Scale(-1.0, Box::new(term)));
                }
                _ => break,
            }
        }
        Ok(match terms.len() {
            1 => terms.remove(0),
            _ => SiteExpr::Sum(terms),
        })
    }

    /// `[<number> *] <atom>`.
    fn parse_site_term(&mut self) -> Result<SiteExpr, ParseError> {
        if matches!(self.peek(), Token::NumberLit(_) | Token::IntegerLit(_)) {
            let c = self.expect_f32()?;
            if self.peek() != Token::Star {
                return Err(self.expected_one_of(&c.to_string(), &["*"], TOPIC));
            }
            self.advance();
            return Ok(SiteExpr::Scale(c, Box::new(self.parse_site_atom()?)));
        }
        self.parse_site_atom()
    }

    /// `ZERO | EMBEDDING | FFN [SHARED] (<value>) | PROJECT(<value> ONTO <name>) | (<value>) | <site>.<point> LAYER <m>
    /// | <name>`, the last a vector capture.
    fn parse_site_atom(&mut self) -> Result<SiteExpr, ParseError> {
        if self.peek() == Token::LParen {
            self.advance();
            let inner = self.nested(Self::parse_site_expr)?;
            self.expect_token(&Token::RParen)?;
            return Ok(inner);
        }
        if is_word(&self.peek(), "ZERO") {
            self.advance();
            return Ok(SiteExpr::Zero);
        }
        if is_word(&self.peek(), "EMBEDDING") {
            self.advance();
            return Ok(SiteExpr::Embedding);
        }
        if is_word(&self.peek(), "PROJECT")
            && matches!(self.tokens.get(self.pos + 1), Some(Token::LParen))
        {
            self.advance();
            self.advance();
            let arg = self.nested(Self::parse_site_expr)?;
            if !is_word(&self.peek(), "ONTO") {
                return Err(self.expected_one_of("PROJECT(<value>", &["ONTO"], TOPIC));
            }
            self.advance();
            let basis = self.parse_name("ONTO", TOPIC)?;
            self.expect_token(&Token::RParen)?;
            return Ok(SiteExpr::Project {
                arg: Box::new(arg),
                basis,
            });
        }
        let next = self.tokens.get(self.pos + 1).cloned();
        let branch = matches!(next, Some(Token::LParen))
            || next.as_ref().is_some_and(|t| is_word(t, "SHARED"));
        if is_word(&self.peek(), "FFN") && branch {
            self.advance();
            let shared = is_word(&self.peek(), "SHARED");
            if shared {
                self.advance();
            }
            self.expect_token(&Token::LParen)?;
            let arg = self.nested(Self::parse_site_expr)?;
            self.expect_token(&Token::RParen)?;
            return Ok(SiteExpr::Ffn {
                arg: Box::new(arg),
                shared,
            });
        }
        if let Token::Ident(name) = self.peek() {
            let next = self.tokens.get(self.pos + 1);
            let dotted = name.contains('.') || matches!(next, Some(Token::Dot));
            let layered = matches!(next, Some(Token::Keyword(Keyword::Layer)));
            if !dotted && !layered {
                self.advance();
                return Ok(SiteExpr::Vector(name));
            }
        }
        Ok(SiteExpr::Point(self.parse_site_ref()?))
    }
}

fn unknown_point(found: &str) -> ParseError {
    ParseError(format!(
        "SITE expected a point ({}), got {found}. Run HELP CAPTURE SITE; for the syntax.",
        SiteRef::NAMES.join(", ")
    ))
}
