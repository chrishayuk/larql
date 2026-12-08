//! GRAPH-ADDR-0 capture tool (GQ2). Natural inference only: no intervention,
//! no provider, no decoding. For every cell of a bank it runs the prompt
//! twice, without an observer and with the capture observer, requires the
//! logits to be bit-identical, and writes the captured rows.
//!
//! Files in OUT_DIR (never overwritten):
//!   ffn_in.f32    FFN input row,              [token position][layer][hidden]
//!   resid.f32     carrier after the FFN write, [token position][layer][hidden]
//!   a_rows.f32    down_proj input a(h),        [token position][declared layer][width]
//!   index.jsonl   one record per cell: token ids, first row, logit hashes
//!   manifest.json sizes, hashes, build, bank and environment; written last
//!
//! Usage: graphaddr_capture BANK.json OUT_DIR LAYER[,LAYER...]
use std::collections::BTreeSet;
use std::error::Error;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use larql_inference::vindex3::{CarrierWriteRecord, StepEvent, StepObserver, SublayerSite};
use larql_vindex::format::vindex3::inspect::inspect_container;
use larql_vindex::format::vindex3::opplan::exec::{
    decode::DecodeSession,
    kv::RowKvState,
    observe::InputSite,
    operands::OperandStore,
    prepared::{ExecutionSlice, PreparedOperands},
    production::ProductionBackend,
};
use larql_vindex::format::vindex3::opplan::plan_component_ops;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

fn refuse<T>(reason: impl Into<String>) -> Result<T> {
    Err(format!("REFUSED: {}", reason.into()).into())
}

fn bits_sha(values: &[f32]) -> String {
    let mut d = Sha256::new();
    for v in values {
        d.update(v.to_bits().to_le_bytes());
    }
    format!("sha256:{:x}", d.finalize())
}

fn file_sha(path: &Path) -> Result<String> {
    Ok(format!("sha256:{:x}", Sha256::digest(std::fs::read(path)?)))
}

#[derive(Default)]
struct Capture {
    a_layers: BTreeSet<usize>,
    ffn_in: Vec<(usize, Vec<f32>)>,
    a: Vec<(usize, Vec<f32>)>,
    resid: Vec<(usize, usize, Vec<f32>)>,
}

impl StepObserver for Capture {
    fn event(&mut self, _: StepEvent) {}
    fn wants_ffn_down_input(&self, layer: usize) -> bool {
        self.a_layers.contains(&layer)
    }
    fn ffn_down_input(&mut self, layer: usize, values: &[f32]) {
        self.a.push((layer, values.to_vec()));
    }
    fn operand_input(&mut self, layer: usize, site: InputSite, values: &[f32]) {
        if site == InputSite::Ffn {
            self.ffn_in.push((layer, values.to_vec()));
        }
    }
    fn carrier_write(&mut self, record: CarrierWriteRecord<'_>) {
        if record.site == SublayerSite::Ffn {
            self.resid.push((record.layer, record.position, record.after.to_vec()));
        }
    }
}

fn put(out: &mut impl Write, row: &[f32]) -> Result<()> {
    for v in row {
        out.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 3 {
        return Err("Usage: graphaddr_capture BANK.json OUT_DIR LAYER[,LAYER...]".into());
    }
    let bank_bytes = std::fs::read(&args[0])?;
    let bank: Value = serde_json::from_slice(&bank_bytes)?;
    let out_dir = PathBuf::from(&args[1]);
    if out_dir.exists() {
        return refuse("output directory exists; a run never overwrites");
    }
    let a_layers: BTreeSet<usize> = args[2].split(',').map(|s| s.parse()).collect::<std::result::Result<_, _>>()?;
    let cells = bank["cells"].as_array().ok_or("bank has no cells")?;
    let container = PathBuf::from(bank["container"].as_str().ok_or("bank has no container")?);
    let tok_sha = format!("sha256:{:x}", Sha256::digest(std::fs::read(container.join("tokenizer.json"))?));
    if Some(tok_sha.trim_start_matches("sha256:")) != bank["tokenizer_sha256"].as_str() {
        return refuse("tokenizer hash differs from the bank's");
    }

    let inspection = inspect_container(&container, true)?;
    let plan = plan_component_ops(&inspection, &container, "target")?.plan.ok_or("plan absent")?;
    let layers = plan.layers.len();
    if a_layers.iter().any(|l| *l >= layers) {
        return refuse("declared layer outside the model");
    }
    let backend = ProductionBackend::new();
    let store = OperandStore::open(&container, &inspection)?;
    let ops = PreparedOperands::load(&plan, &store, &backend, ExecutionSlice::Full)?;
    let hidden = ops.hidden();

    std::fs::create_dir_all(&out_dir)?;
    let open = |name: &str| -> Result<BufWriter<File>> {
        Ok(BufWriter::new(File::options().write(true).create_new(true).open(out_dir.join(name))?))
    };
    let (mut f_in, mut f_res, mut f_a, mut index) = (open("ffn_in.f32")?, open("resid.f32")?, open("a_rows.f32")?, open("index.jsonl")?);
    let (mut positions, mut width, mut differing) = (0usize, 0usize, 0usize);

    for cell in cells {
        let id = cell["id"].as_str().ok_or("cell has no id")?;
        let tokens: Vec<u32> = cell["token_ids"]
            .as_array()
            .ok_or("no token_ids")?
            .iter()
            .map(|t| t.as_u64().map(|x| x as u32).ok_or("bad token id"))
            .collect::<std::result::Result<_, _>>()?;
        let n = tokens.len();

        let mut plain = Vec::new();
        {
            let mut kv = RowKvState::default();
            let mut session = DecodeSession::over_prepared(&plan, &ops, &backend, &mut kv)?;
            for &t in &tokens {
                plain.push(session.step(t)?.logits.ok_or("no logits")?);
            }
        }
        let mut cap = Capture { a_layers: a_layers.clone(), ..Default::default() };
        let mut seen = Vec::new();
        {
            let mut kv = RowKvState::default();
            let mut session = DecodeSession::over_prepared(&plan, &ops, &backend, &mut kv)?;
            for &t in &tokens {
                seen.push(session.step_observed(t, &mut cap)?.logits.ok_or("no logits")?);
            }
        }
        let bad = plain.iter().zip(&seen).filter(|(a, b)| a.iter().zip(b.iter()).any(|(x, y)| x.to_bits() != y.to_bits())).count();
        differing += bad;

        if cap.ffn_in.len() != n * layers || cap.resid.len() != n * layers || cap.a.len() != n * a_layers.len() {
            return refuse(format!("{id}: row count is not positions × layers"));
        }
        for (c, (layer, row)) in cap.ffn_in.iter().enumerate() {
            let (rl, rp, res) = &cap.resid[c];
            if *layer != c % layers || *rl != c % layers || *rp != c / layers || row.len() != hidden || res.len() != hidden {
                return refuse(format!("{id}: capture order is not position-major, layer-minor"));
            }
            put(&mut f_in, row)?;
            put(&mut f_res, res)?;
        }
        let wanted: Vec<usize> = a_layers.iter().copied().collect();
        for (c, (layer, row)) in cap.a.iter().enumerate() {
            if *layer != wanted[c % wanted.len()] {
                return refuse(format!("{id}: a(h) order is not position-major, layer-minor"));
            }
            if width == 0 {
                width = row.len();
            }
            if row.len() != width {
                return refuse(format!("{id}: a(h) width changed"));
            }
            put(&mut f_a, row)?;
        }
        writeln!(
            index,
            "{}",
            json!({"id": id, "n": n, "token_ids": tokens, "first_position": positions,
                   "steps_differing_with_capture": bad,
                   "step_logit_sha256": plain.iter().map(|l| bits_sha(l)).collect::<Vec<_>>()})
        )?;
        positions += n;
        eprintln!("ran {id}");
    }
    for f in [&mut f_in, &mut f_res, &mut f_a, &mut index] {
        f.flush()?;
    }
    drop((f_in, f_res, f_a, index));

    let size = |name: &str| -> Result<u64> { Ok(std::fs::metadata(out_dir.join(name))?.len()) };
    let expect_rows = (positions * layers * hidden * 4) as u64;
    let expect_a = (positions * a_layers.len() * width * 4) as u64;
    let sizes_ok = size("ffn_in.f32")? == expect_rows && size("resid.f32")? == expect_rows && size("a_rows.f32")? == expect_a;
    let manifest = json!({
        "schema": "graphaddr.capture.manifest.v1",
        "status": if differing == 0 && sizes_ok { "complete" } else { "fault" },
        "cells": cells.len(), "positions": positions, "layers": layers, "hidden": hidden, "width": width,
        "a_layers": a_layers, "layout": "position-major, layer-minor; f32 little-endian",
        "steps_differing_with_capture": differing,
        "expected_bytes": {"ffn_in.f32": expect_rows, "resid.f32": expect_rows, "a_rows.f32": expect_a},
        "bytes": {"ffn_in.f32": size("ffn_in.f32")?, "resid.f32": size("resid.f32")?, "a_rows.f32": size("a_rows.f32")?},
        "sha256": {"ffn_in.f32": file_sha(&out_dir.join("ffn_in.f32"))?, "resid.f32": file_sha(&out_dir.join("resid.f32"))?,
                   "a_rows.f32": file_sha(&out_dir.join("a_rows.f32"))?, "index.jsonl": file_sha(&out_dir.join("index.jsonl"))?},
        "bank_sha256": format!("sha256:{:x}", Sha256::digest(&bank_bytes)),
        "tokenizer_sha256": tok_sha,
        "executable_sha256": file_sha(&std::env::current_exe()?)?,
        "env": {
            "LARQL_CPU_MAX_FORMAT": std::env::var("LARQL_CPU_MAX_FORMAT").ok(),
            "LARQL_CPU_ARITHMETIC": std::env::var("LARQL_CPU_ARITHMETIC").ok(),
            "LARQL_KQUANT_EXEC": std::env::var("LARQL_KQUANT_EXEC").ok(),
            "RAYON_NUM_THREADS": std::env::var("RAYON_NUM_THREADS").ok(),
        },
    });
    std::fs::write(out_dir.join("manifest.json"), serde_json::to_vec_pretty(&manifest)?)?;
    if differing != 0 || !sizes_ok {
        return refuse("capture changed logits or a file size is wrong; see manifest");
    }
    Ok(())
}
