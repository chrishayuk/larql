//! The overview's lines are templates, and every one is a whole statement.
//!
//! `HELP;` prints each page's first syntax line. That line is a template in
//! the notation the overview states (`<x>` a placeholder, `[x]` optional,
//! `{a | b}` a choice, `...` a repeat), not a statement to paste. What the
//! tests hold it to is that it is a *whole* one: it ends with `;`, and the
//! shortest statement it describes (every optional part dropped, the first
//! choice taken, each placeholder filled) parses as the page's statement. A
//! skeleton that stops part-way through, with the rest on the next syntax
//! line, fails both (design-inconsistencies D2).

use larql_lql::help::StatementTopic;

use crate::support::statement_pages;

/// What fills a placeholder outside quotes. Inside quotes every placeholder
/// is `x`: any string parses there.
const FILLS: &[(&str, &str)] = &[
    ("<n>", "1"),
    ("<k>", "1"),
    ("<p>", "1"),
    ("<q>", "1"),
    ("<i>", "1"),
    ("<j>", "1"),
    ("<id>", "1"),
    ("<layer>", "1"),
    ("<f>", "0.5"),
    ("<number>", "0.5"),
    ("<prompt>", "p"),
    ("<a>", "p"),
    ("<b>", "p"),
    ("<name>", "n"),
    ("<h>", "L0H0"),
    ("<site>", "logits"),
    ("<condition>", "layer = 1"),
    ("<field>", "target"),
    ("<value>", "\"x\""),
    ("<statement>", "STATS"),
];

/// Placeholders that are one unit with what joins them.
const COMPOUND_FILLS: &[(&str, &str)] = &[("<a>-<b>", "0-1"), ("<site>.<point>", "ffn.write")];

/// The index of the bracket that closes the one at `open`.
fn closing(text: &[char], open: usize, (left, right): (char, char)) -> usize {
    let mut depth = 0;
    for (i, &c) in text.iter().enumerate().skip(open) {
        if c == left {
            depth += 1;
        } else if c == right {
            depth -= 1;
            if depth == 0 {
                return i;
            }
        }
    }
    panic!("unbalanced {left} in {}", text.iter().collect::<String>())
}

/// The first alternative of a choice's body, split on its top-level `|`.
fn first_alternative(body: &[char]) -> String {
    let mut depth = 0;
    for (i, &c) in body.iter().enumerate() {
        match c {
            '{' | '[' | '(' => depth += 1,
            '}' | ']' | ')' => depth -= 1,
            '|' if depth == 0 && body.get(i + 1) != Some(&'>') => {
                return body[..i].iter().collect();
            }
            _ => {}
        }
    }
    body.iter().collect()
}

/// The skeleton with every `[...]` dropped and every `{...}` its first choice.
fn shortest(template: &str) -> String {
    let text: Vec<char> = template.chars().collect();
    let mut out = String::new();
    let mut i = 0;
    while i < text.len() {
        match text[i] {
            '[' => i = closing(&text, i, ('[', ']')) + 1,
            '{' => {
                let end = closing(&text, i, ('{', '}'));
                out.push_str(&shortest(&first_alternative(&text[i + 1..end])));
                i = end + 1;
            }
            c => {
                out.push(c);
                i += 1;
            }
        }
    }
    out
}

/// Fill every placeholder; `Err` names one with no fill.
fn filled(shape: &str) -> Result<String, String> {
    let mut text = shape.replace(", ...", "").replace("...", "");
    for (placeholder, fill) in COMPOUND_FILLS {
        text = text.replace(placeholder, fill);
    }
    let mut out = String::new();
    let mut rest = text.as_str();
    while let Some(open) = rest.find('<') {
        let close = open + rest[open..].find('>').ok_or("an unclosed <")?;
        let placeholder = &rest[open..=close];
        let quoted = rest[..open].ends_with('"');
        let fill = if quoted {
            "x"
        } else {
            FILLS
                .iter()
                .find(|(p, _)| *p == placeholder)
                .map(|(_, fill)| *fill)
                .ok_or_else(|| format!("no fill for {placeholder}"))?
        };
        out.push_str(&rest[..open]);
        out.push_str(fill);
        rest = &rest[close + 1..];
    }
    out.push_str(rest);
    // A dropped optional part leaves a space before the terminator.
    Ok(out
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .replace(" ;", ";"))
}

/// Why the overview line of `topic` is not a whole statement, if it is not.
fn fault(topic: StatementTopic, skeleton: &str) -> Option<String> {
    if !skeleton.trim_end().ends_with(';') {
        return Some(format!("{skeleton}: does not end with \";\""));
    }
    let instance = match filled(&shortest(skeleton)) {
        Ok(instance) => instance,
        Err(e) => return Some(format!("{skeleton}: {e}")),
    };
    match larql_lql::parse(&instance) {
        Ok(statement) if statement.help_topic() == topic => None,
        Ok(statement) => Some(format!(
            "{skeleton}: {instance} parsed as {:?}",
            statement.help_topic()
        )),
        Err(e) => Some(format!("{skeleton}: {instance}: {e}")),
    }
}

#[test]
fn every_overview_line_is_a_whole_statement_template() {
    let faults: Vec<String> = statement_pages()
        .filter_map(|(topic, page)| fault(topic, page.skeleton()))
        .collect();
    assert!(faults.is_empty(), "{faults:#?}");
}

#[test]
fn a_skeleton_cut_off_part_way_is_caught() {
    // The D2 shapes: the first line of a form wrapped over several.
    let cut = "CAPTURE {RESIDUAL | POST_ATTENTION} FROM <prompt> AT {POSITION <n> | POSITIONS (<n>, ...)}";
    assert!(fault(StatementTopic::CaptureResidual, cut).is_some());
    let unterminated = "CAPTURE <site> FOR \"<prompt>\" TO \"<file>.npy\" AS";
    assert!(fault(StatementTopic::Capture, &format!("{unterminated};")).is_some());
}

#[test]
fn the_template_reader_takes_the_shortest_form() {
    assert_eq!(
        filled(&shortest(
            "SELECT {* | <field>, ...} FROM {EDGES | FEATURES} [WHERE <condition> [AND <condition>]...] [LIMIT <n>];"
        )),
        Ok("SELECT * FROM EDGES;".to_string())
    );
    assert_eq!(
        filled(&shortest(
            "CAPTURE <site> FOR \"<prompt>\" TO \"<file>.npy\";"
        )),
        Ok("CAPTURE logits FOR \"x\" TO \"x.npy\";".to_string())
    );
    assert_eq!(
        filled("USE <nothing>;"),
        Err("no fill for <nothing>".to_string())
    );
    assert_eq!(filled("STATS |> STATS;"), Ok("STATS |> STATS;".to_string()));
}
