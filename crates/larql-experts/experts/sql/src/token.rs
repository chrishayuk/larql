//! SQL text to tokens, and a cursor over them.

/// One lexical element. Keywords and names are both `Word`.
#[derive(Clone, Debug, PartialEq)]
pub enum Token {
    Word(String),
    Num(f64),
    Str(String),
    Sym(&'static str),
}

/// Symbols the parser knows, longest first so `<=` is not read as `<`.
const SYMBOLS: [&str; 12] = [
    "<=", ">=", "<>", "!=", "=", "<", ">", "(", ")", ",", "*", ";",
];

/// `None` for text this evaluator has no token for, or an unclosed quote.
pub fn tokens(sql: &str) -> Option<Vec<Token>> {
    let mut out = Vec::new();
    let mut rest = sql.trim_start();
    while let Some(first) = rest.chars().next() {
        let (token, after) = match first {
            '\'' => {
                let (text, after) = quoted(rest, '\'')?;
                (Token::Str(text), after)
            }
            '"' | '`' => {
                let (text, after) = quoted(rest, first)?;
                (Token::Word(text), after)
            }
            c if c.is_alphanumeric() || matches!(c, '_' | '-' | '+' | '.') => {
                let is_part = |c: char| c.is_alphanumeric() || matches!(c, '_' | '.');
                let end = rest[first.len_utf8()..]
                    .find(|c| !is_part(c))
                    .map_or(rest.len(), |at| at + first.len_utf8());
                let text = &rest[..end];
                let token = if c.is_alphabetic() || c == '_' {
                    Token::Word(text.to_string())
                } else {
                    Token::Num(text.parse().ok()?)
                };
                (token, &rest[end..])
            }
            _ => {
                let symbol = SYMBOLS.into_iter().find(|s| rest.starts_with(s))?;
                (Token::Sym(symbol), &rest[symbol.len()..])
            }
        };
        out.push(token);
        rest = after.trim_start();
    }
    Some(out)
}

/// The text between `quote`s at the start of `s`, where a doubled quote stands
/// for one, and what follows it.
fn quoted(s: &str, quote: char) -> Option<(String, &str)> {
    let mut text = String::new();
    let mut chars = s.char_indices().skip(1).peekable();
    while let Some((at, c)) = chars.next() {
        if c != quote {
            text.push(c);
        } else if chars.next_if(|&(_, next)| next == quote).is_some() {
            text.push(quote);
        } else {
            return Some((text, &s[at + quote.len_utf8()..]));
        }
    }
    None
}

/// Reads one statement. Every method leaves the cursor in place when what it
/// asks for is not there.
pub struct Cursor<'a> {
    rest: &'a [Token],
}

impl<'a> Cursor<'a> {
    pub fn new(rest: &'a [Token]) -> Self {
        Self { rest }
    }

    pub fn next(&mut self) -> Option<&'a Token> {
        let (first, rest) = self.rest.split_first()?;
        self.rest = rest;
        Some(first)
    }

    pub fn is_done(&self) -> bool {
        self.rest.is_empty()
    }

    pub fn eat_word(&mut self, word: &str) -> bool {
        let found =
            matches!(self.rest.first(), Some(Token::Word(w)) if w.eq_ignore_ascii_case(word));
        if found {
            self.next();
        }
        found
    }

    pub fn eat(&mut self, symbol: &str) -> bool {
        let found = matches!(self.rest.first(), Some(Token::Sym(s)) if *s == symbol);
        if found {
            self.next();
        }
        found
    }

    pub fn word(&mut self) -> Option<&'a str> {
        let Some(Token::Word(word)) = self.rest.first() else {
            return None;
        };
        self.next();
        Some(word)
    }

    pub fn symbol(&mut self) -> Option<&'static str> {
        let Some(Token::Sym(symbol)) = self.rest.first() else {
            return None;
        };
        self.next();
        Some(symbol)
    }
}
