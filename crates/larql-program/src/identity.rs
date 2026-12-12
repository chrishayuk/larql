//! What a definition and a program are called by their content.
//!
//! A definition's id covers the meaning of everything it calls. Each call is
//! written as the id of the definition called, so a change at any depth
//! changes every caller's id, and a new name for the same body changes none.
//! (QLM-VINDEX-001 hashed the called *name*, so a caller kept its id when the
//! definition it called was edited.)

use std::collections::BTreeMap;

use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::error::{refused, Result};
use crate::ir::{Definition, Op, Program};

const DEFINITION_DOMAIN: &str = "larql-program/definition/1\n";
const PROGRAM_DOMAIN: &str = "larql-program/program/1\n";

/// JSON with keys in order. Programs hold no floats: numbers that matter are
/// decimal strings.
pub fn canonical<T: Serialize>(x: &T) -> String {
    serde_json::to_value(x)
        .map(|v| v.to_string())
        .unwrap_or_default()
}

pub fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

/// The id of every definition, by name. A cycle or an unknown name is refused.
pub fn definition_ids(
    definitions: &BTreeMap<String, Definition>,
) -> Result<BTreeMap<String, String>> {
    let mut done = BTreeMap::new();
    for name in definitions.keys() {
        visit(name, definitions, &mut done, &mut Vec::new())?;
    }
    Ok(done)
}

fn visit<'a>(
    name: &'a str,
    definitions: &'a BTreeMap<String, Definition>,
    done: &mut BTreeMap<String, String>,
    open: &mut Vec<&'a str>,
) -> Result<String> {
    if let Some(id) = done.get(name) {
        return Ok(id.clone());
    }
    if open.contains(&name) {
        return refused(format!(
            "definitions call each other in a cycle: {open:?} -> {name}"
        ));
    }
    let Some(definition) = definitions.get(name) else {
        return refused(format!("definition {name} is not declared"));
    };
    open.push(name);
    let mut by_content = definition.clone();
    for (stmt, source) in by_content.body.iter_mut().zip(&definition.body) {
        if let (Op::Call { def, label }, Op::Call { def: called, .. }) = (&mut stmt.op, &source.op)
        {
            *def = visit(called, definitions, done, open)?;
            // a label names a path for inspection; it does not change what is computed
            *label = None;
        }
    }
    open.pop();
    let id = sha256(format!("{DEFINITION_DOMAIN}{}", canonical(&by_content)).as_bytes());
    done.insert(name.to_string(), id.clone());
    Ok(id)
}

/// The id of a whole program as written, names and observed stages included.
pub fn program_id(program: &Program) -> String {
    sha256(format!("{PROGRAM_DOMAIN}{}", canonical(program)).as_bytes())
}
