//! `SELECT … FROM FEATURES` and `SELECT … NEAREST TO`: which rows are
//! listed, and which columns are printed.

use crate::support::*;

const NO_ROWS: &str = "(no matching features)";

/// The rows of a listing, without its header.
fn rows(out: &str) -> Vec<Vec<String>> {
    out.lines()
        .filter(|line| line.starts_with('L') && !line.starts_with("Layer"))
        .map(|line| line.split_whitespace().map(String::from).collect())
        .collect()
}

fn seeded() -> (larql_lql::Session, tempfile::TempDir) {
    let dir = v2_vindex();
    let mut session = bound(dir.path());
    seed(&mut session);
    (session, dir)
}

#[test]
fn features_lists_the_slots_its_filters_name() {
    let (mut session, _dir) = seeded();
    let all = rows(&run(&mut session, "SELECT * FROM FEATURES;"));
    // Six facts on each of the two layers.
    assert_eq!(all.len(), 12, "{all:?}");

    let layer = rows(&run(
        &mut session,
        "SELECT * FROM FEATURES WHERE layer = 1;",
    ));
    assert_eq!(layer.len(), 6, "{layer:?}");
    assert!(layer.iter().all(|row| row[0] == "L1"), "{layer:?}");

    // The token is matched whole, in any case.
    let token = rows(&run(
        &mut session,
        r#"SELECT * FROM FEATURES WHERE entity = "aLPHA";"#,
    ));
    assert_eq!(token.len(), 2, "{token:?}");
    assert!(token.iter().all(|row| row[2] == "Alpha"), "{token:?}");

    let feature = &all[0][1];
    let slot = rows(&run(
        &mut session,
        &format!(
            "SELECT * FROM FEATURES WHERE layer = 0 AND feature = {};",
            &feature[1..]
        ),
    ));
    assert_eq!(slot, [all[0].clone()]);
}

#[test]
fn features_prints_the_columns_named_in_their_order() {
    let (mut session, _dir) = seeded();
    let out = run(
        &mut session,
        "SELECT layer, target FROM FEATURES WHERE layer = 0 LIMIT 2;",
    );
    let header: Vec<&str> = out.lines().next().unwrap().split_whitespace().collect();
    assert_eq!(header, ["Layer", "Token"], "{out}");
    let listed = rows(&out);
    assert_eq!(listed.len(), 2, "{out}");
    let whole = rows(&run(
        &mut session,
        "SELECT * FROM FEATURES WHERE layer = 0 LIMIT 2;",
    ));
    for (named, all) in listed.iter().zip(&whole) {
        assert_eq!(*named, [all[0].clone(), all[2].clone()], "{out}");
    }
}

#[test]
fn features_says_when_nothing_matches() {
    let (mut session, _dir) = seeded();
    let out = run(
        &mut session,
        r#"SELECT layer FROM FEATURES WHERE entity = "Nowhere";"#,
    );
    assert!(out.ends_with(NO_ROWS), "{out}");
}

#[test]
fn nearest_prints_every_column_or_the_ones_named() {
    let (mut session, _dir) = seeded();
    let whole = run(
        &mut session,
        r#"SELECT * FROM EDGES NEAREST TO "[1]" AT LAYER 1 LIMIT 5;"#,
    );
    let header: Vec<&str> = whole.lines().next().unwrap().split_whitespace().collect();
    assert_eq!(
        header,
        ["Layer", "Feature", "Token", "Also", "Relation", "Score"]
    );
    let whole = rows(&whole);
    assert_eq!(whole.len(), 5, "{whole:?}");
    assert!(whole.iter().all(|row| row[0] == "L1"), "{whole:?}");

    let out = run(
        &mut session,
        r#"SELECT feature, score FROM EDGES NEAREST TO "[1]" AT LAYER 1 LIMIT 5;"#,
    );
    let named: Vec<Vec<&str>> = out
        .lines()
        .skip(2)
        .map(|line| line.split_whitespace().collect())
        .collect();
    assert_eq!(named.len(), whole.len(), "{out}");
    for (named, all) in named.iter().zip(&whole) {
        assert_eq!(*named, [all[1].as_str(), all.last().unwrap()], "{out}");
    }
}

#[test]
fn nearest_says_when_there_is_no_entity_or_no_such_layer() {
    let (mut session, _dir) = seeded();
    let none = run(
        &mut session,
        r#"SELECT * FROM EDGES NEAREST TO "" AT LAYER 1;"#,
    );
    assert!(none.contains("(entity not found)"), "{none}");
    let beyond = run(
        &mut session,
        r#"SELECT * FROM EDGES NEAREST TO "[1]" AT LAYER 99;"#,
    );
    assert!(beyond.ends_with(NO_ROWS), "{beyond}");
}
