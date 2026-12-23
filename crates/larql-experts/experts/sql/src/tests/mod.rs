use super::*;

const PEOPLE: &str = "CREATE TABLE people (id INTEGER PRIMARY KEY, name TEXT, age DECIMAL(5,2)); \
    INSERT INTO people VALUES (1, 'Ann', 30), (2, 'Bob; Jr', 41.5), (3, 'Cy', NULL);";

fn run(statements: &str) -> Option<Value> {
    execute(&format!("{PEOPLE} {statements}"))
}

#[test]
fn a_multi_row_insert_stores_every_row() {
    assert_eq!(run("SELECT COUNT(*) FROM people"), Some(json!(3)));
    assert_eq!(
        run("SELECT name FROM people WHERE id = 2"),
        Some(json!("Bob; Jr"))
    );
}

#[test]
fn an_insert_column_list_says_where_the_values_go() {
    let sql = "INSERT INTO people (name, id) VALUES ('Di', 4); \
        SELECT id, name, age FROM people WHERE id = 4";
    assert_eq!(
        run(sql),
        Some(json!([{"id": 4, "name": "Di", "age": null}]))
    );
}

#[test]
fn conditions_joined_with_and_must_all_hold() {
    let both = "SELECT id FROM people WHERE id >= 2 AND name = 'Cy'";
    assert_eq!(run(both), Some(json!(3)));
    assert_eq!(
        run("SELECT id FROM people WHERE id = 1 AND id = 2"),
        Some(json!([]))
    );
}

#[test]
fn null_matches_no_comparison_and_no_aggregate() {
    assert_eq!(run("SELECT COUNT(age) FROM people"), Some(json!(2)));
    assert_eq!(run("SELECT COUNT(name) FROM people"), Some(json!(3)));
    assert_eq!(
        run("SELECT COUNT(*) FROM people WHERE age != 30"),
        Some(json!(1))
    );
    assert_eq!(run("SELECT AVG(age) FROM people"), Some(json!(35.75)));
    let none = "SELECT SUM(age) FROM people WHERE id = 3";
    assert_eq!(run(none), Some(Value::Null));
}

#[test]
fn aggregates_order_and_limit() {
    assert_eq!(run("SELECT MAX(name) FROM people"), Some(json!("Cy")));
    assert_eq!(run("SELECT MIN(id) AS low FROM people"), Some(json!(1)));
    assert_eq!(run("SELECT SUM(id) FROM people LIMIT 1"), Some(json!(6)));
    assert_eq!(
        run("SELECT id FROM people ORDER BY id DESC LIMIT 2"),
        Some(json!([3, 2]))
    );
    assert_eq!(
        run("SELECT id AS n, name FROM people ORDER BY name ASC LIMIT 1"),
        Some(json!([{"n": 1, "name": "Ann"}]))
    );
    assert_eq!(
        run("SELECT * FROM people WHERE id = 1"),
        Some(json!([{"id": 1, "name": "Ann", "age": 30}]))
    );
}

#[test]
fn quotes_and_signs_are_read() {
    let sql = "CREATE TABLE t (\"a b\" INT, c TEXT); INSERT INTO t VALUES (-5, 'it''s'); \
        SELECT c FROM t WHERE \"a b\" < 0";
    assert_eq!(execute(sql), Some(json!("it's")));
}

/// Each of these used to be answered, wrongly.
#[test]
fn what_is_not_understood_is_declined() {
    for statement in [
        "SELECT id FROM people WHERE colour = 1",
        "SELECT id, colour FROM people",
        "SELECT COUNT(colour) FROM people",
        "SELECT SUM(name) FROM people",
        "SELECT MIN(id), MAX(id) FROM people",
        "SELECT id FROM people WHERE id = 1 OR id = 2",
        "SELECT id FROM people WHERE name LIKE 'A%'",
        "SELECT id FROM people ORDER BY colour",
        "SELECT id FROM people ORDER BY name, id",
        "SELECT name FROM people GROUP BY name",
        "SELECT SUM(id) FROM people LIMIT 0",
        "SELECT id FROM people LIMIT -1",
        "SELECT id FROM people WHERE name = 'open",
        "INSERT INTO people VALUES (4, 'Di'); SELECT COUNT(*) FROM people",
        "INSERT INTO people (id, id) VALUES (4, 5); SELECT COUNT(*) FROM people",
        "INSERT INTO missing VALUES (1); SELECT COUNT(*) FROM people",
        "DELETE FROM people WHERE id = 1; SELECT COUNT(*) FROM people",
        "CREATE VIEW v; SELECT COUNT(*) FROM people",
    ] {
        assert_eq!(run(statement), None, "{statement}");
    }
}

#[test]
fn a_table_can_be_replaced_or_kept() {
    let kept = "CREATE TABLE IF NOT EXISTS people (x INT); SELECT COUNT(*) FROM people";
    assert_eq!(run(kept), Some(json!(3)));
    let replaced = "CREATE TABLE people (x INT); SELECT COUNT(*) FROM people";
    assert_eq!(run(replaced), Some(json!(0)));
}
