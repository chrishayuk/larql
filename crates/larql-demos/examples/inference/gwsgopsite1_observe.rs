//! GW-SG-OPSITE-1 observational run.
//!
//! Runs each prompt unmodified and records, at the final prompt position
//! only, every query head's attention distribution and the carrier after
//! each sublayer write, at every layer. It arms no intervention. See
//! `docs/gw-sg-opsite-1.md`.
use std::error::Error;
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use larql_inference::vindex3::{CarrierWriteRecord, StepEvent, StepObserver, SublayerSite};
use larql_vindex::format::vindex3::inspect::inspect_container;
use larql_vindex::format::vindex3::opplan::exec::{
    decode::DecodeSession,
    kv::RowKvState,
    observe::{AttentionHeadRecord, NoopObserver},
    operands::OperandStore,
    prepared::{ExecutionSlice, PreparedOperands},
    production::ProductionBackend,
};
use larql_vindex::format::vindex3::opplan::plan_component_ops;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

const SCHEMA: &str = "larql.gwsgopsite1.protocol.v1";
const MANIFEST_SCHEMA: &str = "larql.gwsgopsite1.manifest.v1";
/// Writes per layer at one position: attention, then FFN.
const SITES: usize = 2;

/// One head's distribution at the observed position.
struct Head {
    layer: usize,
    head: usize,
    source_start: usize,
    weights: Vec<f32>,
}

/// Everything recorded at the final prompt position of one prompt.
struct Tap {
    target: usize,
    heads: Vec<Head>,
    /// `(layer, site)` of each carrier, in the order written.
    order: Vec<(usize, usize)>,
    carriers: Vec<f32>,
}

impl StepObserver for Tap {
    fn event(&mut self, _: StepEvent) {}
    fn wants_attention_heads(&self) -> bool {
        true
    }
    fn wants_attention_heads_at(&self, _layer: usize, position: usize) -> bool {
        position == self.target
    }
    fn attention_head(&mut self, layer: usize, record: AttentionHeadRecord<'_>) {
        if record.position == self.target {
            self.heads.push(Head {
                layer,
                head: record.head,
                source_start: record.source_start,
                weights: record.weights.to_vec(),
            });
        }
    }
    fn carrier_write(&mut self, record: CarrierWriteRecord<'_>) {
        if record.position != self.target {
            return;
        }
        let site = match record.site {
            SublayerSite::Attention => 0,
            _ => 1,
        };
        self.order.push((record.layer, site));
        self.carriers.extend_from_slice(record.after);
    }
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

fn partial(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(".partial");
    name.into()
}

fn tokens(row: &Value) -> Result<Vec<u32>> {
    let ids = row["token_ids"]
        .as_array()
        .ok_or("token ids absent")?
        .iter()
        .map(|t| {
            t.as_u64()
                .map(|t| t as u32)
                .ok_or("token id is not unsigned")
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    if ids.is_empty() {
        return Err("empty prompt".into());
    }
    Ok(ids)
}

/// The carriers of one position must be one per (layer, site), in order.
fn complete_order(order: &[(usize, usize)], layers: usize) -> bool {
    order.len() == layers * SITES
        && order
            .iter()
            .enumerate()
            .all(|(i, &(layer, site))| layer == i / SITES && site == i % SITES)
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 2 {
        return Err("Usage: gwsgopsite1_observe PROTOCOL OUTPUT".into());
    }
    let protocol_path = Path::new(&args[0]);
    let value: Value = serde_json::from_slice(&std::fs::read(protocol_path)?)?;
    if value["schema"] != SCHEMA || value["stage"] != "observation_only" {
        return Err("not an observation-only protocol".into());
    }
    let input = Path::new(value["input"]["path"].as_str().ok_or("input path absent")?);
    if value["input"]["sha256"] != file_sha(input)?.as_str() {
        return Err("frozen input changed".into());
    }
    let rows = value["rows"].as_array().ok_or("rows absent")?;
    if rows.is_empty() {
        return Err("no rows".into());
    }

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
    let (layers, hidden) = (plan.layers.len(), ops.hidden());

    let output = Path::new(&args[1]);
    std::fs::create_dir(output)?;
    let lines = output.join("observations.jsonl");
    let carriers = output.join("carriers.f32");
    let mut out = BufWriter::new(
        File::options()
            .write(true)
            .create_new(true)
            .open(partial(&lines))?,
    );
    let mut raw = BufWriter::new(
        File::options()
            .write(true)
            .create_new(true)
            .open(partial(&carriers))?,
    );
    let mut heads_per_layer = 0;
    for (index, row) in rows.iter().enumerate() {
        let ids = tokens(row)?;
        let target = ids.len() - 1;
        let mut tap = Tap {
            target,
            heads: Vec::new(),
            order: Vec::new(),
            carriers: Vec::new(),
        };
        let mut kv = RowKvState::default();
        let mut session = DecodeSession::over_prepared(&plan, &ops, &backend, &mut kv)?;
        for &token in &ids[..target] {
            session.step_observed(token, &mut NoopObserver)?;
        }
        session.step_observed(ids[target], &mut tap)?;
        if !complete_order(&tap.order, layers)
            || tap.carriers.len() != layers * SITES * hidden
            || tap.heads.is_empty()
            || (tap.heads.len() / layers) * layers != tap.heads.len()
        {
            return Err(format!("incomplete observation at row {index}").into());
        }
        heads_per_layer = tap.heads.len() / layers;
        for value in &tap.carriers {
            raw.write_all(&value.to_le_bytes())?;
        }
        let heads: Vec<Value> = tap
            .heads
            .iter()
            .map(|h| json!([h.layer, h.head, h.source_start, h.weights]))
            .collect();
        writeln!(
            out,
            "{}",
            json!({"edge_id": row["edge_id"], "heads": heads})
        )?;
        eprintln!("observed {}/{}", index + 1, rows.len());
    }
    out.flush()?;
    raw.flush()?;
    drop(out);
    drop(raw);
    std::fs::rename(partial(&lines), &lines)?;
    std::fs::rename(partial(&carriers), &carriers)?;

    let manifest = json!({
        "schema": MANIFEST_SCHEMA,
        "stage": "observation_only",
        "status": "complete",
        "protocol_sha256": file_sha(protocol_path)?,
        "executable_sha256": file_sha(&std::env::current_exe()?)?,
        "plan_sha256": plan_sha,
        "rows": rows.len(),
        "layers": layers,
        "sites": SITES,
        "hidden": hidden,
        "heads_per_layer": heads_per_layer,
        "interventions": 0,
        "lines_sha256": file_sha(&lines)?,
        "carriers_sha256": file_sha(&carriers)?,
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
    fn the_carrier_order_must_be_every_layer_attention_then_ffn() {
        assert!(complete_order(&[(0, 0), (0, 1), (1, 0), (1, 1)], 2));
        assert!(!complete_order(&[(0, 0), (0, 1), (1, 0)], 2));
        assert!(!complete_order(&[(0, 1), (0, 0), (1, 0), (1, 1)], 2));
        assert!(!complete_order(&[(0, 0), (0, 1), (2, 0), (2, 1)], 2));
    }

    #[test]
    fn prompts_parse_and_an_empty_or_malformed_one_is_refused() {
        assert_eq!(tokens(&json!({"token_ids": [2, 7]})).unwrap(), vec![2, 7]);
        assert!(tokens(&json!({"token_ids": []})).is_err());
        assert!(tokens(&json!({"token_ids": [-1]})).is_err());
        assert!(tokens(&json!({})).is_err());
    }

    #[test]
    fn only_the_observed_position_is_recorded() {
        let mut tap = Tap {
            target: 3,
            heads: Vec::new(),
            order: Vec::new(),
            carriers: Vec::new(),
        };
        assert!(tap.wants_attention_heads_at(0, 3));
        assert!(!tap.wants_attention_heads_at(0, 2));
        let after = [1.0_f32, 2.0];
        let record = |position, site| CarrierWriteRecord {
            layer: 0,
            site,
            position,
            delta: &after,
            after: &after,
            layer_scale: None,
        };
        tap.carrier_write(record(2, SublayerSite::Attention));
        assert!(tap.order.is_empty());
        tap.carrier_write(record(3, SublayerSite::Attention));
        tap.carrier_write(record(3, SublayerSite::Ffn));
        assert_eq!(tap.order, vec![(0, 0), (0, 1)]);
        assert_eq!(tap.carriers, vec![1.0, 2.0, 1.0, 2.0]);
    }
}
