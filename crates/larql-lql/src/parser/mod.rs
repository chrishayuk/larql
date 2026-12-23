//! LQL Parser — recursive descent from token stream to AST.

mod attention;
mod capture;
mod expected;
mod export;
mod help;
mod helpers;
mod introspection;
mod lifecycle;
mod mutation;
mod patch;
mod query;
mod residual;
mod site;
mod trace;

#[cfg(test)]
mod tests;

use crate::ast::*;
use crate::lexer::{Keyword, Token};

/// How deeply a statement may nest `(`: list values in a `WHERE` or `SET`,
/// and the value expressions of `WITH SITE … FROM`.
///
/// The parser recurses once per level and the text can come from a client, so
/// the depth is bounded: a stack overflow aborts the process, which no caller
/// can catch. No statement in the grammar needs more than a few levels.
pub(crate) const MAX_NESTING_DEPTH: usize = 32;

pub struct Parser {
    pub(crate) tokens: Vec<Token>,
    pub(crate) pos: usize,
    /// Levels of `(` the parser is inside, at most [`MAX_NESTING_DEPTH`].
    depth: usize,
}

#[derive(Debug, Clone)]
pub struct ParseError(pub String);

impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Parse error: {}", self.0)
    }
}

impl std::error::Error for ParseError {}

impl Parser {
    pub fn new(tokens: Vec<Token>) -> Self {
        Self {
            tokens,
            pos: 0,
            depth: 0,
        }
    }

    /// Run `inner` one nesting level down, or refuse past the limit. Every
    /// rule that recurses into itself goes through here.
    fn nested<T>(
        &mut self,
        inner: impl FnOnce(&mut Self) -> Result<T, ParseError>,
    ) -> Result<T, ParseError> {
        if self.depth >= MAX_NESTING_DEPTH {
            return Err(ParseError(format!(
                "parentheses nested more than {MAX_NESTING_DEPTH} deep: flatten the expression"
            )));
        }
        self.depth += 1;
        let result = inner(self);
        self.depth -= 1;
        result
    }

    pub fn parse(&mut self) -> Result<Statement, ParseError> {
        let stmt = self.parse_statement()?;
        let stmt = if self.check_pipe() {
            self.advance();
            let right = self.parse_statement()?;
            Statement::Pipe {
                left: Box::new(stmt),
                right: Box::new(right),
            }
        } else {
            stmt
        };

        if !matches!(self.peek(), Token::Eof) {
            return Err(ParseError(format!(
                "unexpected trailing token: {:?}",
                self.peek()
            )));
        }

        Ok(stmt)
    }

    fn parse_statement(&mut self) -> Result<Statement, ParseError> {
        match self.peek() {
            Token::Keyword(Keyword::Extract) => self.parse_extract(),
            Token::Keyword(Keyword::Compile) => self.parse_compile(),
            Token::Keyword(Keyword::Diff) => self.parse_diff(),
            Token::Keyword(Keyword::Use) => self.parse_use(),
            Token::Keyword(Keyword::Walk) => self.parse_walk(),
            Token::Keyword(Keyword::Infer) => self.parse_infer(),
            Token::Keyword(Keyword::Select) => self.parse_select(),
            Token::Keyword(Keyword::Describe) => self.parse_describe(),
            Token::Keyword(Keyword::Explain) => self.parse_explain(),
            Token::Keyword(Keyword::Insert) => self.parse_insert(),
            Token::Keyword(Keyword::Delete) => self.parse_delete(),
            Token::Keyword(Keyword::Update) => self.parse_update(),
            Token::Keyword(Keyword::Merge) => self.parse_merge(),
            Token::Keyword(Keyword::Rebalance) => self.parse_rebalance(),
            Token::Keyword(Keyword::Show) => self.parse_show(),
            Token::Keyword(Keyword::Stats) => self.parse_stats(),
            Token::Keyword(Keyword::Verify) => self.parse_verify(),
            Token::Keyword(Keyword::Begin) => self.parse_begin(),
            Token::Keyword(Keyword::Save) => self.parse_save(),
            Token::Keyword(Keyword::Apply) => self.parse_apply(),
            Token::Keyword(Keyword::Remove) => self.parse_remove(),
            Token::Keyword(Keyword::Trace) => self.parse_trace(),
            Token::Keyword(Keyword::Compact) => self.parse_compact(),
            Token::Keyword(Keyword::Attention) => self.parse_attention(),
            Token::Ident(ref s) if s.eq_ignore_ascii_case("LET") => self.parse_let(),
            Token::Ident(ref s) if s.eq_ignore_ascii_case("INDUCTION") => self.parse_induction(),
            Token::Ident(ref s) if s.eq_ignore_ascii_case("PREVIOUS") => {
                self.parse_previous_token()
            }
            Token::Keyword(Keyword::Compare) => self.parse_compare_residual(),
            Token::Ident(ref s) if s.eq_ignore_ascii_case("LENS") => self.parse_lens(),
            Token::Ident(ref s) if s.eq_ignore_ascii_case("IMPORT") => self.parse_import_capture(),
            // `ADD` is a word in this position, not a reserved keyword.
            Token::Ident(ref s) if s.eq_ignore_ascii_case("ADD") => self.parse_add_low_rank(),
            Token::Ident(ref s) if s.eq_ignore_ascii_case("DISCARD") => {
                self.parse_discard_weight_edits()
            }
            Token::Ident(ref s) if s.eq_ignore_ascii_case("EXPORT") => self.parse_export_weight(),
            Token::Ident(ref s) if s.eq_ignore_ascii_case("CAPTURE") => self.parse_capture(),
            Token::Ident(ref s) if s.eq_ignore_ascii_case("HELP") => self.parse_help(),
            _ => Err(self.unknown_statement()),
        }
    }
}

/// Convenience: parse a string directly into a Statement.
pub fn parse(input: &str) -> Result<Statement, Box<dyn std::error::Error>> {
    let mut lexer = crate::lexer::Lexer::new(input);
    let tokens = lexer.tokenise()?;
    let mut parser = Parser::new(tokens);
    Ok(parser.parse()?)
}
