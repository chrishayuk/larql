//! GW-ANSWER-PATH-1 rung 1 observational runner.
//!
//! Teacher-forces each row's tokens and, from a declared position onward,
//! reads the carrier after every layer through the model's own output head
//! at a fixed set of candidate answer tokens. Optionally continues greedily.
//! It arms no intervention and replaces nothing. See
//! `docs/gw-answer-path-1-rung1.md`.
use std::error::Error;
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use larql_inference::vindex3::{CarrierWriteRecord, StepEvent, StepObserver, SublayerSite};
use larql_vindex::format::vindex3::inspect::inspect_container;
use larql_vindex::format::vindex3::opplan::exec::{
    decode::DecodeSession,
    kv::RowKvState,
    observe::NoopObserver,
    operands::OperandStore,
    prepared::{ExecutionSlice, PreparedOperands},
    production::ProductionBackend,
};
use larql_vindex::format::vindex3::opplan::plan_component_ops;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

const SCHEMA: &str = "larql.gwanswerpath1.protocol.v1";
const MANIFEST_SCHEMA: &str = "larql.gwanswerpath1.manifest.v1";
/// The candidate sets, in the order a row's results are written.
const SETS: [&str; 2] = ["seat", "country"];
/// The last layer's lens reading must be the step's own logits to within this.
const HEAD_TOLERANCE: f32 = 1e-3;

/// The carrier after each layer's FFN write at one position.
struct Tap {
    target: usize,
    layers: Vec<Vec<f32>>,
}

impl StepObserver for Tap {
    fn event(&mut self, _: StepEvent) {}
    fn carrier_write(&mut self, record: CarrierWriteRecord<'_>) {
        if record.position == self.target && record.site == SublayerSite::Ffn {
            let mut carrier = record.after.to_vec();
            if let Some(scale) = record.layer_scale {
                for value in &mut carrier {
                    *value *= scale;
                }
            }
            self.layers.push(carrier);
        }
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

fn ids(value: &Value, what: &str) -> Result<Vec<u32>> {
    value
        .as_array()
        .ok_or_else(|| format!("{what} absent"))?
        .iter()
        .map(|t| {
            t.as_u64()
                .map(|t| t as u32)
                .ok_or_else(|| format!("{what} is not unsigned").into())
        })
        .collect()
}

/// The greedy token: the largest logit, the lowest index on a tie.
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

/// Forced choice within one candidate set: the rank of the row's own answer
/// (1 is best; a candidate ties in the answer's favour) and the top token.
/// `own` and `candidates` index into `logits`.
fn forced_choice(logits: &[f32], candidates: &[usize], own: &[usize]) -> (usize, usize) {
    let best_own = own
        .iter()
        .map(|&i| logits[i])
        .fold(f32::NEG_INFINITY, f32::max);
    let rank = 1 + candidates
        .iter()
        .filter(|i| !own.contains(i) && logits[**i] > best_own)
        .count();
    let top =
        candidates.iter().copied().fold(
            candidates[0],
            |a, b| if logits[b] > logits[a] { b } else { a },
        );
    (rank, top)
}

/// Rank of the best of `own` among every token of the vocabulary (1 is best;
/// a tie counts for the answer). `own` holds token ids.
fn vocabulary_rank(logits: &[f32], own: &[u32]) -> usize {
    let best = own
        .iter()
        .map(|&t| logits[t as usize])
        .fold(f32::NEG_INFINITY, f32::max);
    1 + logits.iter().filter(|value| **value > best).count()
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 2 {
        return Err("Usage: gwanswerpath1_observe PROTOCOL OUTPUT".into());
    }
    let protocol_path = Path::new(&args[0]);
    let value: Value = serde_json::from_slice(&std::fs::read(protocol_path)?)?;
    if value["schema"] != SCHEMA || value["stage"] != "observation_only" {
        return Err("not an observation-only protocol".into());
    }
    let pool = Path::new(value["pool"]["path"].as_str().ok_or("pool path absent")?);
    if value["pool"]["sha256"] != file_sha(pool)?.as_str() {
        return Err("frozen pool changed".into());
    }
    let rows = value["rows"].as_array().ok_or("rows absent")?;
    if rows.is_empty() {
        return Err("no rows".into());
    }

    // One selected head over every candidate token; each set indexes into it.
    let mut tokens: Vec<u32> = Vec::new();
    let mut sets: Vec<Vec<usize>> = Vec::new();
    for name in SETS {
        let mut members = Vec::new();
        for token in ids(&value["candidates"][name], "candidate set")? {
            let index = match tokens.iter().position(|t| *t == token) {
                Some(index) => index,
                None => {
                    tokens.push(token);
                    tokens.len() - 1
                }
            };
            members.push(index);
        }
        if members.is_empty() {
            return Err("empty candidate set".into());
        }
        sets.push(members);
    }
    let locate = |list: Vec<u32>| -> Result<Vec<usize>> {
        list.iter()
            .map(|t| {
                tokens
                    .iter()
                    .position(|c| c == t)
                    .ok_or_else(|| "a row's own answer token is not a candidate".into())
            })
            .collect()
    };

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
    let layers = plan.layers.len();
    let selected = ops.select_output_head(&tokens)?;

    let output = Path::new(&args[1]);
    std::fs::create_dir(output)?;
    let lines = output.join("observations.jsonl");
    let mut out = BufWriter::new(
        File::options()
            .write(true)
            .create_new(true)
            .open(partial(&lines))?,
    );
    for (index, row) in rows.iter().enumerate() {
        let forced = ids(&row["token_ids"], "token ids")?;
        let read_from = row["read_from"].as_u64().ok_or("read_from absent")? as usize;
        let greedy = row["greedy"].as_u64().unwrap_or(0) as usize;
        if forced.is_empty() || read_from >= forced.len() {
            return Err(format!("row {index} reads past its tokens").into());
        }
        let own = [
            locate(ids(&row["own"]["seat"], "own seat")?)?,
            locate(ids(&row["own"]["country"], "own country")?)?,
        ];
        let mut kv = RowKvState::default();
        let mut session = DecodeSession::over_prepared(&plan, &ops, &backend, &mut kv)?;
        let mut logits = None;
        let mut positions = Vec::new();
        for (position, &token) in forced.iter().enumerate() {
            if position < read_from {
                logits = session.step_observed(token, &mut NoopObserver)?.logits;
                continue;
            }
            let mut tap = Tap {
                target: position,
                layers: Vec::new(),
            };
            let step = session.step_observed(token, &mut tap)?.logits;
            let step = step.ok_or("step returned no logits")?;
            if tap.layers.len() != layers {
                return Err(
                    format!("row {index}: incomplete layers at position {position}").into(),
                );
            }
            let mut per_layer = Vec::with_capacity(layers);
            for (layer, carrier) in tap.layers.iter().enumerate() {
                let lens = ops.readout_carrier_selected(&backend, carrier, &selected)?;
                if layer + 1 == layers {
                    // The last layer's reading is the model's own next-token logits.
                    for (i, &token) in tokens.iter().enumerate() {
                        if (lens[i] - step[token as usize]).abs() > HEAD_TOLERANCE {
                            return Err(format!(
                                "row {index}: head reading departs from the step logits"
                            )
                            .into());
                        }
                    }
                }
                let mut cell = Vec::with_capacity(4);
                for (set, own) in sets.iter().zip(&own) {
                    let (rank, top) = forced_choice(&lens, set, own);
                    cell.push(json!(rank));
                    cell.push(json!(tokens[top]));
                }
                per_layer.push(Value::Array(cell));
            }
            // The forced choice is relative to a candidate set; this is not.
            let vocab_rank: Vec<usize> = own
                .iter()
                .map(|own| {
                    let ids: Vec<u32> = own.iter().map(|&i| tokens[i]).collect();
                    vocabulary_rank(&step, &ids)
                })
                .collect();
            positions.push(json!({"position": position, "next": argmax(&step)?,
                                  "vocab_rank": vocab_rank, "layers": per_layer}));
            logits = Some(step);
        }
        let mut continuation = Vec::with_capacity(greedy);
        for step in 0..greedy {
            let current = logits.take().ok_or("step returned no logits")?;
            let token = argmax(&current)?;
            continuation.push(token);
            if step + 1 < greedy {
                logits = session.step_observed(token, &mut NoopObserver)?.logits;
            }
        }
        writeln!(
            out,
            "{}",
            json!({"row_id": row["row_id"], "positions": positions,
                   "continuation": continuation})
        )?;
        eprintln!("observed {}/{}", index + 1, rows.len());
    }
    out.flush()?;
    drop(out);
    std::fs::rename(partial(&lines), &lines)?;

    let manifest = json!({
        "schema": MANIFEST_SCHEMA,
        "stage": "observation_only",
        "status": "complete",
        "protocol_sha256": file_sha(protocol_path)?,
        "pool_sha256": value["pool"]["sha256"],
        "executable_sha256": file_sha(&std::env::current_exe()?)?,
        "plan_sha256": plan_sha,
        "rows": rows.len(),
        "layers": layers,
        "candidate_tokens": tokens.len(),
        "interventions": 0,
        "lines_sha256": file_sha(&lines)?,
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
    fn forced_choice_ranks_the_own_answer_within_its_set_only() {
        //            0    1    2    3    4
        let logits = [1.0, 5.0, 3.0, 9.0, 2.0];
        // Set {0,1,2}: own answer 2 is beaten by 1 only; 3 is outside the set.
        assert_eq!(forced_choice(&logits, &[0, 1, 2], &[2]), (2, 1));
        // The own answer is the best of its set.
        assert_eq!(forced_choice(&logits, &[0, 2, 4], &[2]), (1, 2));
        // Two accepted tokens: the better one counts, and neither is a rival.
        assert_eq!(forced_choice(&logits, &[0, 1, 2], &[0, 1]), (1, 1));
        // A tie does not count against the answer.
        assert_eq!(forced_choice(&[2.0, 2.0], &[0, 1], &[0]), (1, 0));
    }

    #[test]
    fn vocabulary_rank_counts_every_token_above_the_best_accepted_one() {
        let logits = [1.0, 5.0, 3.0, 9.0, 2.0];
        assert_eq!(vocabulary_rank(&logits, &[2]), 3);
        assert_eq!(vocabulary_rank(&logits, &[2, 1]), 2);
        assert_eq!(vocabulary_rank(&logits, &[3]), 1);
        assert_eq!(vocabulary_rank(&[2.0, 2.0], &[1]), 1);
    }

    #[test]
    fn argmax_takes_the_lowest_index_on_a_tie_and_refuses_non_finite() {
        assert_eq!(argmax(&[0.0, 3.0, 3.0]).unwrap(), 1);
        assert!(argmax(&[f32::NAN]).is_err());
        assert!(argmax(&[]).is_err());
    }

    #[test]
    fn the_tap_keeps_only_ffn_writes_at_its_position_in_layer_order() {
        let mut tap = Tap {
            target: 2,
            layers: Vec::new(),
        };
        let after = [1.0_f32];
        let record = |layer, site, position, layer_scale| CarrierWriteRecord {
            layer,
            site,
            position,
            delta: &after,
            after: &after,
            layer_scale,
        };
        tap.carrier_write(record(0, SublayerSite::Attention, 2, None));
        tap.carrier_write(record(0, SublayerSite::Ffn, 1, None));
        tap.carrier_write(record(0, SublayerSite::Ffn, 2, None));
        tap.carrier_write(record(1, SublayerSite::Ffn, 2, Some(2.0)));
        assert_eq!(tap.layers, vec![vec![1.0], vec![2.0]]);
    }

    #[test]
    fn token_lists_parse_and_refuse_malformed_values() {
        assert_eq!(ids(&json!([2, 7]), "x").unwrap(), vec![2, 7]);
        assert!(ids(&json!([-1]), "x").is_err());
        assert!(ids(&json!(null), "x").is_err());
    }
}
