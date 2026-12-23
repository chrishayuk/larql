//! # SQL expert
//!
//! In-memory evaluator for a small subset of SQL. A single `execute` call
//! accepts a script containing `CREATE TABLE` / `INSERT INTO` / `SELECT`
//! statements separated by `;`. State lives only for the duration of the
//! call — there is no cross-call table persistence.
//!
//! Supported:
//!   - `INSERT INTO t [(columns)] VALUES (…), (…)`
//!   - `SELECT` of `*`, a comma-separated column list, or one of `COUNT(*)`,
//!     `COUNT(col)`, `SUM(col)`, `AVG(col)`, `MIN(col)`, `MAX(col)`; an item
//!     may be named with `AS`
//!   - `WHERE col OP value [AND …]` with `=`, `!=`, `<>`, `<`, `<=`, `>`, `>=`
//!   - `ORDER BY col [ASC|DESC]`
//!   - `LIMIT n`
//!
//! A script with anything else in it, an unknown name or a row of the wrong
//! width is declined as a whole. Skipping the part that was not understood
//! would answer a different question.
//!
//! ## Ops
//!
//! - `execute {sql: string} → Value`
//!
//! Return shape: aggregates and single-row/single-column selects return a
//! scalar; multi-column selects return an object per row; multi-row selects
//! return an array.

mod token;

use std::cmp::Ordering;

use expert_interface::{arg_str, expert_exports, json, Value};
use token::{tokens, Cursor, Token};

expert_exports!(
    id = "sql",
    tier = 1,
    description = "In-memory SQL evaluator: CREATE TABLE, INSERT, SELECT with aggregates and WHERE",
    version = "0.3.0",
    ops = [
        ("execute", ["sql"]),
    ],
    dispatch = dispatch
);

/// Two numbers closer than this are equal, as are a number and its integer.
const EQUAL_WITHIN: f64 = 1e-12;
const INTEGER_WITHIN: f64 = 1e-10;

/// First words of a `CREATE TABLE` entry that is a constraint, not a column.
const CONSTRAINTS: [&str; 5] = ["PRIMARY", "FOREIGN", "UNIQUE", "CHECK", "CONSTRAINT"];

fn dispatch(op: &str, args: &Value) -> Option<Value> {
    match op {
        "execute" => execute(arg_str(args, "sql")?),
        _ => None,
    }
}

/// The result of the last `SELECT`, or `None` when any statement is not
/// supported.
fn execute(sql: &str) -> Option<Value> {
    let tokens = tokens(sql)?;
    let mut tables: Vec<Table> = Vec::new();
    let mut last = None;
    for statement in tokens.split(|t| *t == Token::Sym(";")) {
        let mut cursor = Cursor::new(statement);
        if cursor.is_done() {
            continue;
        }
        if cursor.eat_word("CREATE") {
            create(&mut cursor, &mut tables)?;
        } else if cursor.eat_word("INSERT") {
            insert(&mut cursor, &mut tables)?;
        } else if cursor.eat_word("SELECT") {
            last = Some(select(&mut cursor, &tables)?);
        } else {
            return None;
        }
        if !cursor.is_done() {
            return None;
        }
    }
    last
}

#[derive(Clone)]
enum Cell {
    Num(f64),
    Str(String),
    Null,
}

impl Cell {
    fn as_f64(&self) -> Option<f64> {
        match self {
            Cell::Num(n) => Some(*n),
            Cell::Str(s) => s.parse::<f64>().ok(),
            Cell::Null => None,
        }
    }

    fn to_json(&self) -> Value {
        match self {
            Cell::Num(n) => number(*n),
            Cell::Str(s) => json!(s),
            Cell::Null => Value::Null,
        }
    }

    /// How two cells compare, or `None` when either is NULL, which compares
    /// with nothing. Text that reads as a number compares as one.
    fn compare(&self, other: &Cell) -> Option<Ordering> {
        let text = |cell: &Cell| match cell {
            Cell::Str(s) => Some(s.to_ascii_lowercase()),
            Cell::Num(n) => Some(n.to_string()),
            Cell::Null => None,
        };
        match (self.as_f64(), other.as_f64()) {
            (Some(a), Some(b)) if (a - b).abs() < EQUAL_WITHIN => Some(Ordering::Equal),
            (Some(a), Some(b)) => a.partial_cmp(&b),
            _ => Some(text(self)?.cmp(&text(other)?)),
        }
    }
}

fn number(n: f64) -> Value {
    if (n - (n as i64 as f64)).abs() < INTEGER_WITHIN {
        json!(n as i64)
    } else {
        json!(n)
    }
}

struct Table {
    name: String,
    columns: Vec<String>,
    rows: Vec<Vec<Cell>>,
}

impl Table {
    fn column(&self, name: &str) -> Option<usize> {
        self.columns
            .iter()
            .position(|c| c.eq_ignore_ascii_case(name))
    }
}

fn find_table(tables: &[Table], name: &str) -> Option<usize> {
    tables
        .iter()
        .position(|t| t.name.eq_ignore_ascii_case(name))
}

fn create(cursor: &mut Cursor, tables: &mut Vec<Table>) -> Option<()> {
    if !cursor.eat_word("TABLE") {
        return None;
    }
    let keep_existing = cursor.eat_word("IF");
    if keep_existing && !(cursor.eat_word("NOT") && cursor.eat_word("EXISTS")) {
        return None;
    }
    let name = cursor.word()?;
    let columns = column_definitions(cursor)?;
    if columns.is_empty() {
        return None;
    }
    if let Some(at) = find_table(tables, name) {
        if keep_existing {
            return Some(());
        }
        tables.remove(at);
    }
    tables.push(Table {
        name: name.to_string(),
        columns,
        rows: Vec::new(),
    });
    Some(())
}

/// The names in `(name type …, name type …)`. Types are not used.
fn column_definitions(cursor: &mut Cursor) -> Option<Vec<String>> {
    if !cursor.eat("(") {
        return None;
    }
    let mut columns = Vec::new();
    loop {
        let first = cursor.word()?;
        if !CONSTRAINTS.iter().any(|c| c.eq_ignore_ascii_case(first)) {
            columns.push(first.to_string());
        }
        // A type or constraint may hold parentheses of its own.
        let mut depth = 0usize;
        loop {
            match cursor.next()? {
                Token::Sym("(") => depth += 1,
                Token::Sym(")") if depth == 0 => return Some(columns),
                Token::Sym(")") => depth -= 1,
                Token::Sym(",") if depth == 0 => break,
                _ => {}
            }
        }
    }
}

fn insert(cursor: &mut Cursor, tables: &mut [Table]) -> Option<()> {
    if !cursor.eat_word("INTO") {
        return None;
    }
    let at = find_table(tables, cursor.word()?)?;
    let table = &mut tables[at];
    let targets: Vec<usize> = if cursor.eat("(") {
        list(cursor, |c| table.column(c.word()?))?
    } else {
        (0..table.columns.len()).collect()
    };
    let repeated = |(i, column): (usize, &usize)| targets[..i].contains(column);
    if targets.iter().enumerate().any(repeated) || !cursor.eat_word("VALUES") {
        return None;
    }
    loop {
        if !cursor.eat("(") {
            return None;
        }
        let values = list(cursor, literal)?;
        if values.len() != targets.len() {
            return None;
        }
        let mut row = vec![Cell::Null; table.columns.len()];
        for (&column, value) in targets.iter().zip(values) {
            row[column] = value;
        }
        table.rows.push(row);
        if !cursor.eat(",") {
            return Some(());
        }
    }
}

/// `item, item, …)`, the opening parenthesis already read.
fn list<T>(cursor: &mut Cursor, item: impl Fn(&mut Cursor) -> Option<T>) -> Option<Vec<T>> {
    let mut items = vec![item(cursor)?];
    while cursor.eat(",") {
        items.push(item(cursor)?);
    }
    cursor.eat(")").then_some(items)
}

/// A bare word is taken as text: scripts written by a model often leave the
/// quotes out.
fn literal(cursor: &mut Cursor) -> Option<Cell> {
    match cursor.next()? {
        Token::Num(n) => Some(Cell::Num(*n)),
        Token::Str(s) => Some(Cell::Str(s.clone())),
        Token::Word(w) if w.eq_ignore_ascii_case("NULL") => Some(Cell::Null),
        Token::Word(w) => Some(Cell::Str(w.clone())),
        Token::Sym(_) => None,
    }
}

/// One entry of a select list, before the table it reads is known.
enum Item<'a> {
    Column { name: &'a str, label: &'a str },
    /// `column` is `None` for `COUNT(*)`.
    Aggregate { function: &'a str, column: Option<&'a str> },
}

fn select(cursor: &mut Cursor, tables: &[Table]) -> Option<Value> {
    let everything = cursor.eat("*");
    let mut items = Vec::new();
    if !everything {
        items.push(select_item(cursor)?);
        while cursor.eat(",") {
            items.push(select_item(cursor)?);
        }
    }
    if !cursor.eat_word("FROM") {
        return None;
    }
    let table = &tables[find_table(tables, cursor.word()?)?];

    let mut rows: Vec<&Vec<Cell>> = table.rows.iter().collect();
    if cursor.eat_word("WHERE") {
        loop {
            let column = table.column(cursor.word()?)?;
            let accepts = comparison(cursor.symbol()?)?;
            let value = literal(cursor)?;
            rows.retain(|row| row[column].compare(&value).is_some_and(accepts));
            if !cursor.eat_word("AND") {
                break;
            }
        }
    }
    if cursor.eat_word("ORDER") {
        if !cursor.eat_word("BY") {
            return None;
        }
        let column = table.column(cursor.word()?)?;
        let descending = cursor.eat_word("DESC");
        if !descending {
            cursor.eat_word("ASC");
        }
        rows.sort_by(|a, b| {
            let order = a[column].compare(&b[column]).unwrap_or(Ordering::Equal);
            if descending {
                order.reverse()
            } else {
                order
            }
        });
    }
    let limit = if cursor.eat_word("LIMIT") {
        match cursor.next()? {
            Token::Num(n) if *n >= 0.0 && n.fract() == 0.0 => Some(*n as usize),
            _ => return None,
        }
    } else {
        None
    };

    if let [Item::Aggregate { function, column }] = items[..] {
        // The one result row is there for any limit but zero.
        return match limit {
            Some(0) => None,
            _ => aggregate(function, column, table, &rows),
        };
    }
    rows.truncate(limit.unwrap_or(usize::MAX));
    project(&items, table, &rows)
}

fn select_item<'a>(cursor: &mut Cursor<'a>) -> Option<Item<'a>> {
    let name = cursor.word()?;
    let item = if cursor.eat("(") {
        let column = if cursor.eat("*") {
            None
        } else {
            Some(cursor.word()?)
        };
        if !cursor.eat(")") {
            return None;
        }
        Item::Aggregate {
            function: name,
            column,
        }
    } else {
        Item::Column { name, label: name }
    };
    if !cursor.eat_word("AS") {
        return Some(item);
    }
    let label = cursor.word()?;
    Some(match item {
        Item::Column { name, .. } => Item::Column { name, label },
        // An aggregate is returned as a bare value, which has no label.
        aggregate => aggregate,
    })
}

fn comparison(op: &str) -> Option<fn(Ordering) -> bool> {
    Some(match op {
        "=" => Ordering::is_eq,
        "!=" | "<>" => Ordering::is_ne,
        "<" => Ordering::is_lt,
        "<=" => Ordering::is_le,
        ">" => Ordering::is_gt,
        ">=" => Ordering::is_ge,
        _ => return None,
    })
}

/// An aggregate over the non-NULL cells of `column`.
fn aggregate(
    function: &str,
    column: Option<&str>,
    table: &Table,
    rows: &[&Vec<Cell>],
) -> Option<Value> {
    let function = function.to_ascii_uppercase();
    let Some(column) = column else {
        return (function == "COUNT").then(|| json!(rows.len()));
    };
    let column = table.column(column)?;
    let cells: Vec<&Cell> = rows
        .iter()
        .map(|row| &row[column])
        .filter(|cell| !matches!(cell, Cell::Null))
        .collect();
    match function.as_str() {
        "COUNT" => Some(json!(cells.len())),
        "SUM" | "AVG" => {
            // Text in the column has no sum; leaving it out would give the
            // sum of something else.
            let values: Vec<f64> = cells.iter().map(|c| c.as_f64()).collect::<Option<_>>()?;
            if values.is_empty() {
                return Some(Value::Null);
            }
            let sum: f64 = values.iter().sum();
            let divisor = if function == "AVG" { values.len() } else { 1 };
            Some(number(sum / divisor as f64))
        }
        "MIN" | "MAX" => {
            let order = |a: &&&Cell, b: &&&Cell| a.compare(b).unwrap_or(Ordering::Equal);
            let found = if function == "MIN" {
                cells.iter().min_by(order)
            } else {
                cells.iter().max_by(order)
            };
            Some(found.map_or(Value::Null, |cell| cell.to_json()))
        }
        _ => None,
    }
}

/// The selected columns of `rows`; every column when `items` is empty (`*`).
fn project(items: &[Item], table: &Table, rows: &[&Vec<Cell>]) -> Option<Value> {
    let columns: Vec<(&str, usize)> = if items.is_empty() {
        let names = table.columns.iter().map(String::as_str);
        names.enumerate().map(|(i, name)| (name, i)).collect()
    } else {
        items
            .iter()
            .map(|item| match item {
                Item::Column { name, label } => Some((*label, table.column(name)?)),
                Item::Aggregate { .. } => None,
            })
            .collect::<Option<_>>()?
    };
    if let ([_], [(_, column)]) = (items, &columns[..]) {
        let mut values: Vec<Value> = rows.iter().map(|row| row[*column].to_json()).collect();
        return Some(match values.len() {
            1 => values.remove(0),
            _ => json!(values),
        });
    }
    let objects: Vec<Value> = rows
        .iter()
        .map(|row| {
            let fields = columns
                .iter()
                .map(|&(label, column)| (label.to_string(), row[column].to_json()));
            Value::Object(fields.collect())
        })
        .collect();
    Some(json!(objects))
}

#[cfg(test)]
mod tests;
