//! Splitting text into statements, by the lexer's own rules for strings and
//! comments. A splitter that disagrees with the lexer runs text its author
//! commented out, or swallows statements after an apostrophe in a comment.

/// `input` without its `--` comments. A comment runs to the end of its line,
/// and only starts outside a string; the newline stays.
pub(crate) fn strip_comments(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    let mut quote = Quote::default();
    while let Some(ch) = chars.next() {
        if !quote.is_open() && ch == '-' && chars.peek() == Some(&'-') {
            while chars.next_if(|&c| c != '\n').is_some() {}
            continue;
        }
        quote.feed(ch);
        out.push(ch);
    }
    out
}

/// The statements of `input`: split on semicolons outside strings, without
/// comments, trimmed, and with empty ones left out.
pub(crate) fn batch_statements(input: &str) -> Vec<String> {
    split_statements(&strip_comments(input))
        .into_iter()
        .map(|text| text.trim().to_string())
        .filter(|text| !text.is_empty())
        .collect()
}

/// Split comment-free text after each semicolon outside a string.
fn split_statements(input: &str) -> Vec<String> {
    let mut statements = Vec::new();
    let mut current = String::new();
    let mut quote = Quote::default();
    for ch in input.chars() {
        let ends = ch == ';' && !quote.is_open();
        quote.feed(ch);
        current.push(ch);
        if ends {
            statements.push(std::mem::take(&mut current));
        }
    }
    if !current.trim().is_empty() {
        statements.push(current);
    }
    statements
}

/// Whether the scan is inside a string literal. The lexer decodes `\"` inside
/// a string as a quote, so an escaped quote does not close it.
#[derive(Default)]
struct Quote {
    open: Option<char>,
    escaped: bool,
}

impl Quote {
    fn is_open(&self) -> bool {
        self.open.is_some()
    }

    fn feed(&mut self, ch: char) {
        match self.open {
            Some(_) if self.escaped => self.escaped = false,
            Some(_) if ch == '\\' => self.escaped = true,
            Some(quote) if ch == quote => self.open = None,
            Some(_) => {}
            None if ch == '"' || ch == '\'' => self.open = Some(ch),
            None => {}
        }
    }
}

#[cfg(test)]
mod tests;
