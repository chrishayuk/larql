//! Introspection statement parsers: SHOW (RELATIONS, LAYERS, FEATURES, MODELS), STATS.

use super::{ParseError, Parser};
use crate::ast::*;
use crate::lexer::{Keyword, Token};

impl Parser {
    pub(crate) fn parse_show(&mut self) -> Result<Statement, ParseError> {
        self.expect_keyword(Keyword::Show)?;

        match self.peek() {
            Token::Keyword(Keyword::Relations) => {
                self.advance();
                let mut layer = None;
                let mut with_examples = false;
                let mut mode = DescribeMode::default();

                loop {
                    match self.peek() {
                        Token::Keyword(Keyword::At) => {
                            self.advance();
                            self.expect_keyword(Keyword::Layer)?;
                            layer = Some(self.expect_u32()?);
                        }
                        Token::Keyword(Keyword::With) => {
                            self.advance();
                            self.expect_keyword(Keyword::Examples)?;
                            with_examples = true;
                        }
                        Token::Keyword(Keyword::Verbose) => {
                            self.advance();
                            mode = DescribeMode::Verbose;
                        }
                        Token::Keyword(Keyword::Brief) => {
                            self.advance();
                            mode = DescribeMode::Brief;
                        }
                        Token::Keyword(Keyword::Raw) => {
                            self.advance();
                            mode = DescribeMode::Raw;
                        }
                        _ => break,
                    }
                }
                self.eat_semicolon();
                Ok(Statement::ShowRelations {
                    layer,
                    with_examples,
                    mode,
                })
            }
            Token::Keyword(Keyword::Layers) => {
                self.advance();
                let range = if self.check_keyword(Keyword::Range) {
                    self.advance();
                    Some(self.parse_range()?)
                } else if matches!(self.peek(), Token::IntegerLit(_)) {
                    Some(self.parse_range()?)
                } else {
                    None
                };
                self.eat_semicolon();
                Ok(Statement::ShowLayers { range })
            }
            Token::Keyword(Keyword::Features) => {
                self.advance();
                let layer = self.expect_u32()?;

                let conditions = if self.check_keyword(Keyword::Where) {
                    self.advance();
                    self.parse_conditions()?
                } else {
                    vec![]
                };

                let limit = if self.check_keyword(Keyword::Limit) {
                    self.advance();
                    Some(self.expect_u32()?)
                } else {
                    None
                };

                self.eat_semicolon();
                Ok(Statement::ShowFeatures {
                    layer,
                    conditions,
                    limit,
                })
            }
            Token::Keyword(Keyword::Entities) => {
                self.advance();
                let layer = if self.check_keyword(Keyword::At) {
                    self.advance();
                    self.expect_keyword(Keyword::Layer)?;
                    Some(self.expect_u32()?)
                } else if matches!(self.peek(), Token::IntegerLit(_)) {
                    Some(self.expect_u32()?)
                } else {
                    None
                };
                let limit = if self.check_keyword(Keyword::Limit) {
                    self.advance();
                    Some(self.expect_u32()?)
                } else {
                    None
                };
                self.eat_semicolon();
                Ok(Statement::ShowEntities { layer, limit })
            }
            Token::Keyword(Keyword::Models) => {
                self.advance();
                self.eat_semicolon();
                Ok(Statement::ShowModels)
            }
            Token::Keyword(Keyword::Patches) => {
                self.advance();
                self.eat_semicolon();
                Ok(Statement::ShowPatches)
            }
            Token::Keyword(Keyword::Compact) => {
                self.advance();
                self.expect_keyword_after("SHOW", Keyword::Status)?;
                self.eat_semicolon();
                Ok(Statement::ShowCompactStatus)
            }
            Token::Keyword(Keyword::Components) => {
                self.advance();
                self.eat_semicolon();
                Ok(Statement::ShowComponents)
            }
            Token::Keyword(Keyword::Representations) => {
                self.advance();
                let object = self.maybe_object_filter()?;
                self.eat_semicolon();
                Ok(Statement::ShowRepresentations { object })
            }
            // `PROMPTS` and `CAPTURES` are words in this position, not reserved keywords.
            Token::Ident(ref s) if s.eq_ignore_ascii_case("PROMPTS") => {
                self.advance();
                self.eat_semicolon();
                Ok(Statement::ShowPrompts)
            }
            Token::Ident(ref s) if s.eq_ignore_ascii_case("CAPTURES") => {
                self.advance();
                self.eat_semicolon();
                Ok(Statement::ShowCaptures)
            }
            // `TENSORS` is a word in this position, not a reserved keyword.
            Token::Ident(ref s) if s.eq_ignore_ascii_case("TENSORS") => {
                self.advance();
                let filter = self.maybe_object_filter()?;
                self.eat_semicolon();
                Ok(Statement::ShowTensors { filter })
            }
            Token::Keyword(Keyword::Provenance) => {
                self.advance();
                let object = self.maybe_object_filter()?;
                self.eat_semicolon();
                Ok(Statement::ShowProvenance { object })
            }
            Token::Keyword(Keyword::Authority) => {
                self.advance();
                self.eat_semicolon();
                Ok(Statement::ShowAuthority)
            }
            _ => Err(self.expected_after("SHOW")),
        }
    }

    /// An optional object filter after SHOW REPRESENTATIONS / SHOW
    /// PROVENANCE — a quoted string, since logical object ids carry
    /// dots and digits the identifier lexer would split.
    fn maybe_object_filter(&mut self) -> Result<Option<String>, ParseError> {
        if let Token::StringLit(_) = self.peek() {
            Ok(Some(self.expect_string()?))
        } else {
            Ok(None)
        }
    }

    /// `VERIFY REPRESENTATION "<container>" USING CONTRACT "<id>" AGAINST
    /// "<source>"`. The words after VERIFY are contextual, not reserved, so
    /// they stay usable as unquoted names elsewhere in the language.
    pub(crate) fn parse_verify(&mut self) -> Result<Statement, ParseError> {
        self.expect_keyword(Keyword::Verify)?;
        if matches!(self.peek(), Token::Ident(ref got) if got.eq_ignore_ascii_case("OPERATOR")) {
            self.advance();
            let operator = self.expect_string()?;
            self.expect_word("USING")?;
            self.expect_word("CONTRACT")?;
            let contract = self.expect_string()?;
            self.expect_keyword(Keyword::In)?;
            self.expect_word("WITNESS")?;
            let witness = self.expect_string()?;
            self.expect_word("AGAINST")?;
            let container = self.expect_string()?;
            self.eat_semicolon();
            return Ok(Statement::VerifyOperator {
                operator,
                contract,
                witness,
                container,
            });
        }
        if matches!(self.peek(), Token::Keyword(Keyword::Patch)) {
            self.advance();
            let patch = self.expect_string()?;
            self.expect_word("USING")?;
            self.expect_word("CONTRACT")?;
            let contract = self.expect_string()?;
            self.expect_keyword(Keyword::From)?;
            let base = self.expect_string()?;
            self.expect_word("AGAINST")?;
            let container = self.expect_string()?;
            self.eat_semicolon();
            return Ok(Statement::VerifyPatch {
                patch,
                contract,
                base,
                container,
            });
        }
        if matches!(self.peek(), Token::Ident(ref got) if got.eq_ignore_ascii_case("LEDGER")) {
            self.advance();
            let container = self.expect_string()?;
            self.expect_word("USING")?;
            self.expect_word("CONTRACT")?;
            let contract = self.expect_string()?;
            self.expect_keyword(Keyword::From)?;
            let base = self.expect_string()?;
            self.eat_semicolon();
            return Ok(Statement::VerifyLedger {
                container,
                contract,
                base,
            });
        }
        if self.expect_word("REPRESENTATION").is_err() {
            return Err(self.expected_after("VERIFY"));
        }
        let container = self.expect_string()?;
        self.expect_word("USING")?;
        self.expect_word("CONTRACT")?;
        let contract = self.expect_string()?;
        self.expect_word("AGAINST")?;
        let source = self.expect_string()?;
        self.eat_semicolon();
        Ok(Statement::VerifyRepresentation {
            container,
            contract,
            source,
        })
    }

    fn expect_word(&mut self, word: &str) -> Result<(), ParseError> {
        match self.peek() {
            Token::Ident(ref got) if got.eq_ignore_ascii_case(word) => {
                self.advance();
                Ok(())
            }
            got => Err(ParseError(format!("expected {word}, got {got:?}"))),
        }
    }

    pub(crate) fn parse_stats(&mut self) -> Result<Statement, ParseError> {
        self.expect_keyword(Keyword::Stats)?;
        let vindex = if let Token::StringLit(_) = self.peek() {
            Some(self.expect_string()?)
        } else {
            None
        };
        self.eat_semicolon();
        Ok(Statement::Stats { vindex })
    }
}
