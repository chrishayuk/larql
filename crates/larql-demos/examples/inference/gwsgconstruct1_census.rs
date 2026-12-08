//! GW-SG-CONSTRUCT-1 natural-only census.
//!
//! Runs each prompt unmodified and records the greedy continuation. It
//! arms no intervention and attaches no observer: no carrier, head value or
//! attention distribution is captured, by construction. See
//! `docs/gw-sg-construct-1-population.md`.
use std::error::Error;
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use larql_vindex::format::vindex3::inspect::inspect_container;
use larql_vindex::format::vindex3::opplan::exec::{
    decode::DecodeSession,
    kv::RowKvState,
    operands::OperandStore,
    prepared::{ExecutionSlice, PreparedOperands},
    production::ProductionBackend,
};
use larql_vindex::format::vindex3::opplan::{plan_component_ops, ComponentOpPlan};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

const SCHEMA: &str = "larql.gwsgconstruct1.census-protocol.v1";
const MANIFEST_SCHEMA: &str = "larql.gwsgconstruct1.census-manifest.v1";

struct Row {
    edge_id: String,
    tokens: Vec<u32>,
}

fn sha(bytes: &[u8]) -> String {
    format!("sha256:{:x}", Sha256::digest(bytes))
}

fn file_sha(path: &Path) -> Result<String> {
    let mut file = File::open(path)?;
    let mut digest = Sha256::new();
    let mut block = vec![0_u8; 1024 * 1024];
    loop {
        let size = file.read(&mut block)?;
        if size == 0 {
            break;
        }
        digest.update(&block[..size]);
    }
    Ok(format!("sha256:{:x}", digest.finalize()))
}

fn logits_sha(logits: &[f32]) -> String {
    let mut digest = Sha256::new();
    for value in logits {
        digest.update(value.to_bits().to_le_bytes());
    }
    format!("sha256:{:x}", digest.finalize())
}

/// The greedy token: the largest logit, the lowest index on a tie. A
/// non-finite logit refuses.
fn argmax(logits: &[f32]) -> Result<u32> {
    if logits.is_empty() {
        return Err("empty logits".into());
    }
    let mut best = 0;
    for (index, value) in logits.iter().enumerate() {
        if !value.is_finite() {
            return Err("non-finite logit".into());
        }
        if *value > logits[best] {
            best = index;
        }
    }
    Ok(best as u32)
}

fn parse_rows(value: &Value) -> Result<Vec<Row>> {
    let mut rows = Vec::new();
    for row in value["rows"].as_array().ok_or("rows absent")? {
        let tokens = row["token_ids"]
            .as_array()
            .ok_or("token ids absent")?
            .iter()
            .map(|t| {
                t.as_u64()
                    .map(|t| t as u32)
                    .ok_or("token id is not unsigned")
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        if tokens.is_empty() {
            return Err("empty prompt".into());
        }
        rows.push(Row {
            edge_id: row["edge_id"].as_str().ok_or("edge id absent")?.to_string(),
            tokens,
        });
    }
    if rows.is_empty() {
        return Err("no rows".into());
    }
    Ok(rows)
}

/// One unmodified prompt and its greedy continuation.
fn natural(
    row: &Row,
    steps: usize,
    plan: &ComponentOpPlan,
    ops: &PreparedOperands,
    backend: &ProductionBackend,
) -> Result<(Vec<u32>, Vec<String>)> {
    let mut kv = RowKvState::default();
    let mut session = DecodeSession::over_prepared(plan, ops, backend, &mut kv)?;
    let mut logits = None;
    for &token in &row.tokens {
        logits = session.step(token)?.logits;
    }
    let (mut continuation, mut hashes) = (Vec::with_capacity(steps), Vec::with_capacity(steps));
    for step in 0..steps {
        let current = logits.take().ok_or("step returned no logits")?;
        let token = argmax(&current)?;
        hashes.push(logits_sha(&current));
        continuation.push(token);
        if step + 1 < steps {
            logits = session.step(token)?.logits;
        }
    }
    Ok((continuation, hashes))
}

fn partial(lines: &Path) -> PathBuf {
    let mut name = lines.as_os_str().to_owned();
    name.push(".partial");
    name.into()
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 2 {
        return Err("Usage: gwsgconstruct1_census PROTOCOL OUTPUT".into());
    }
    let protocol_path = Path::new(&args[0]);
    let value: Value = serde_json::from_slice(&std::fs::read(protocol_path)?)?;
    if value["schema"] != SCHEMA || value["stage"] != "natural_only_census" {
        return Err("not a natural-only census protocol".into());
    }
    let population = Path::new(
        value["population"]["path"]
            .as_str()
            .ok_or("population path absent")?,
    );
    if value["population"]["sha256"] != file_sha(population)?.as_str() {
        return Err("frozen population changed".into());
    }
    let rows = parse_rows(&value)?;
    let steps = value["continuation_tokens"]
        .as_u64()
        .ok_or("continuation length absent")? as usize;

    let container = Path::new(value["container"].as_str().ok_or("container absent")?);
    let inspection = inspect_container(container, true)?;
    let outcome = plan_component_ops(&inspection, container, "target")?;
    if !inspection.is_coherent() || !outcome.closed() {
        return Err("incoherent model".into());
    }
    let plan = outcome.plan.ok_or("plan absent")?;
    let plan_sha = sha(&serde_json::to_vec(&plan)?);
    let store = OperandStore::open(container, &inspection)?;
    let backend = ProductionBackend::new();
    let ops = PreparedOperands::load(&plan, &store, &backend, ExecutionSlice::Full)?;

    let output = Path::new(&args[1]);
    std::fs::create_dir(output)?;
    let lines = output.join("natural.jsonl");
    let pending = partial(&lines);
    let mut out = BufWriter::new(
        File::options()
            .write(true)
            .create_new(true)
            .open(&pending)?,
    );
    for (index, row) in rows.iter().enumerate() {
        let (continuation, hashes) = natural(row, steps, &plan, &ops, &backend)?;
        let record = json!({
            "edge_id": row.edge_id,
            "continuation": continuation,
            "logit_sha256": hashes,
        });
        writeln!(out, "{record}")?;
        eprintln!("natural {}/{}", index + 1, rows.len());
    }
    out.flush()?;
    drop(out);
    std::fs::rename(&pending, &lines)?;

    // The manifest is written last and atomically: only its presence with
    // status `complete` admits the census.
    let manifest = json!({
        "schema": MANIFEST_SCHEMA,
        "stage": "natural_only_census",
        "status": "complete",
        "protocol_sha256": file_sha(protocol_path)?,
        "population_sha256": value["population"]["sha256"],
        "executable_sha256": file_sha(&std::env::current_exe()?)?,
        "plan_sha256": plan_sha,
        "rows": rows.len(),
        "lines_sha256": file_sha(&lines)?,
        "interventions": 0,
        "observers": 0,
    });
    let pending = output.join("manifest.json.partial");
    std::fs::write(&pending, serde_json::to_vec_pretty(&manifest)?)?;
    std::fs::rename(pending, output.join("manifest.json"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn argmax_takes_the_lowest_index_on_a_tie_and_refuses_non_finite() {
        assert_eq!(argmax(&[0.0, 3.0, 3.0, -1.0]).unwrap(), 1);
        assert!(argmax(&[0.0, f32::NAN]).is_err());
        assert!(argmax(&[]).is_err());
    }

    #[test]
    fn rows_parse_and_refuse_an_empty_prompt_or_population() {
        let rows = parse_rows(&json!({"rows": [{"edge_id": "a", "token_ids": [2, 7]}]})).unwrap();
        assert_eq!(
            (rows[0].edge_id.as_str(), rows[0].tokens.as_slice()),
            ("a", &[2_u32, 7][..])
        );
        assert!(parse_rows(&json!({"rows": [{"edge_id": "a", "token_ids": []}]})).is_err());
        assert!(parse_rows(&json!({"rows": []})).is_err());
        assert!(parse_rows(&json!({"rows": [{"edge_id": "a", "token_ids": [-1]}]})).is_err());
    }

    #[test]
    fn logit_hashes_distinguish_bit_patterns() {
        assert_ne!(logits_sha(&[0.0]), logits_sha(&[-0.0]));
    }

    #[test]
    fn the_partial_name_appends_to_the_file_name() {
        assert_eq!(
            partial(Path::new("out/natural.jsonl")),
            PathBuf::from("out/natural.jsonl.partial")
        );
    }
}
