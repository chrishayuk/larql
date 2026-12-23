//! The nesting limit both recursive rules share.

use super::parse;
use crate::parser::MAX_NESTING_DEPTH;

/// std's default for a spawned thread, which is what a server's session
/// thread has.
const THREAD_STACK_BYTES: usize = 2 * 1024 * 1024;
/// The statement length `larql-server` accepts on `/v1/query`.
const SERVER_STATEMENT_BYTES: usize = 8 * 1024;
/// Deep enough to exhaust any stack without the limit.
const DEEP: usize = 200_000;

/// The recursive rules: the text before the nest, its innermost value, and
/// the text that opens and closes one level.
const RULES: [(&str, &str, &str, &str); 4] = [
    ("SELECT * FROM EDGES WHERE entity = ", "(", "1", ")"),
    (
        "INFER \"x\" WITH SITE ffn.write LAYER 0 FROM ",
        "(",
        "ZERO",
        ")",
    ),
    (
        "INFER \"x\" WITH SITE ffn.write LAYER 0 FROM ",
        "FFN(",
        "ZERO",
        ")",
    ),
    (
        "INFER \"x\" WITH SITE ffn.write LAYER 0 FROM ",
        "PROJECT(",
        "ZERO",
        " ONTO b)",
    ),
];

fn nest((head, open, value, close): (&str, &str, &str, &str), depth: usize) -> String {
    format!(
        "{head}{}{value}{};",
        open.repeat(depth),
        close.repeat(depth)
    )
}

fn parse_on_small_stack(text: String) -> Result<(), String> {
    std::thread::Builder::new()
        .stack_size(THREAD_STACK_BYTES)
        .spawn(move || parse(&text).map(|_| ()).map_err(|e| e.to_string()))
        .expect("the thread starts")
        .join()
        .expect("the parser returns")
}

#[test]
fn nesting_up_to_the_limit_parses_on_a_server_thread() {
    for rule in RULES {
        parse_on_small_stack(nest(rule, MAX_NESTING_DEPTH))
            .unwrap_or_else(|e| panic!("{}: {e}", rule.1));
    }
}

#[test]
fn nesting_past_the_limit_is_an_error_that_names_it() {
    for rule in RULES {
        let depths = [
            MAX_NESTING_DEPTH + 1,
            SERVER_STATEMENT_BYTES / rule.1.len(),
            DEEP,
        ];
        for depth in depths {
            let error = parse_on_small_stack(nest(rule, depth)).unwrap_err();
            assert!(
                error.contains(&format!("nested more than {MAX_NESTING_DEPTH} deep")),
                "{} at {depth}: {error}",
                rule.1
            );
        }
    }
}

#[test]
fn an_unclosed_nest_is_refused_too() {
    let text = format!("SELECT * FROM EDGES WHERE entity = {}", "(".repeat(DEEP));
    let error = parse_on_small_stack(text).unwrap_err();
    assert!(error.contains("nested more than"), "{error}");
}

#[test]
fn siblings_do_not_count_as_depth() {
    let list = vec!["(1)"; MAX_NESTING_DEPTH * 4].join(", ");
    parse(&format!("SELECT * FROM EDGES WHERE entity IN ({list});"))
        .expect("one level of siblings");
}
