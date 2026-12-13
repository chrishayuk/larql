//! EXPERIMENTAL (QLM-VINDEX-002). The research harness: import the first
//! experiment's artifact, and write every observed value of every position in
//! that experiment's trace format, so the same comparison applies.
//!
//! ```text
//! declared_program import ARTIFACT OUT
//! declared_program inspect|verify CONTAINER
//! declared_program run CONTAINER INPUTS OUT [--kernels]
//! declared_program changes CONTAINER INPUTS CHANGES OUT
//! declared_program resume CONTAINER INPUTS [OTHER_CONTAINER]
//! declared_program lookup CONTAINER
//! ```

use std::collections::BTreeMap;
use std::error::Error;
use std::fs;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::{Arc, Mutex};

use larql_inference::program::{ProgramModel, ProgramSession, Scores};
use larql_vindex::format::program::runtime::{
    admit::admit,
    identity::sha256,
    ir::Class,
    kernel::{Kernel, Kernels, Ran},
    run::Override,
    Budget, Data, Limits, Machine, ProgramError, Tensor, Value,
};
use larql_vindex::format::program::{
    write_program_container, ProgramContainer, ProgramSource, Vocabulary,
};
use serde::Deserialize;
use serde_json::{json, Value as Json};

type R<T> = Result<T, Box<dyn Error>>;

const LIMITS: Limits = Limits {
    elements: 1 << 26,
    statements: 4096,
    depth: 16,
};
const BUDGET: Budget = Budget {
    work_per_step: 1 << 34,
};

#[derive(Deserialize)]
struct Inputs {
    sequences: Vec<Sequence>,
}
#[derive(Deserialize)]
struct Sequence {
    ids: Vec<u32>,
}

fn json_file(path: &str) -> R<Json> {
    Ok(serde_json::from_slice(&fs::read(path)?)?)
}

/// The first experiment's manifest and payloads, as a container. The program
/// and every byte of every operand are carried over unchanged.
fn import(from: &str, to: &str) -> R<()> {
    let mut manifest = json_file(&format!("{from}/manifest.json"))?;
    let payload = |entry: &Json| -> R<Vec<u8>> {
        let digest = entry["payload"].as_str().ok_or("no payload")?;
        let bytes = fs::read(format!("{from}/payloads/{digest}"))?;
        if sha256(&bytes) != digest {
            return Err(format!("payload {digest} is not its digest").into());
        }
        Ok(bytes)
    };
    let mut operands: BTreeMap<String, Value> = BTreeMap::new();
    let mut declared = json!({});
    for (name, entry) in manifest["operands"].as_object().ok_or("no operands")? {
        let shape: Vec<usize> = serde_json::from_value(entry["shape"].clone())?;
        let bytes = payload(entry)?;
        let words = bytes.as_chunks::<8>().0.iter();
        let data = match entry["dtype"].as_str() {
            Some("f64") => Data::F64(words.map(|w| f64::from_le_bytes(*w)).collect()),
            Some("i64") => Data::I64(words.map(|w| i64::from_le_bytes(*w)).collect()),
            other => return Err(format!("operand {name}: {other:?}").into()),
        };
        operands.insert(name.clone(), Arc::new(Tensor::new(shape, data)?));
        declared[name] = json!({"dtype": entry["dtype"], "shape": entry["shape"]});
    }
    let words = String::from_utf8(payload(&manifest["vocabulary"])?)?;
    let tokens: Vec<String> = words.lines().map(String::from).collect();
    let end = manifest["vocabulary"]["end"].as_u64().ok_or("no end")? as usize;
    let numbers = manifest["numerics"].clone();
    let declaration = json!({
        "program": manifest["program"].take(),
        "numerics": {"order": numbers["order"], "authority": numbers["authority"],
                     "tolerance": numbers["tolerance"], "class": "empirical"},
        "operands": declared,
        "carried": manifest["carried"].take(),
    });
    let mut source = manifest["source"].take();
    source["artifact"] = manifest["id"].take();
    let source = ProgramSource {
        model: "qlm",
        source,
        declaration: serde_json::from_value(declaration)?,
        operands: &operands,
        vocabulary: Some(Vocabulary {
            tokens: &tokens,
            special: BTreeMap::from([("end".to_string(), end)]),
        }),
    };
    write_program_container(Path::new(to), source, LIMITS)?;
    Ok(())
}

/// The scores are the program's last result, whatever it calls them.
fn scores(container: &ProgramContainer) -> &str {
    let returns = &container.admitted().program().entries["step"].returns;
    &returns[returns.len() - 1]
}

/// The exact memory's lookup on two binary searches. Its definition compares
/// every key and holds for keys in any order; this needs them sorted. The
/// definition also subtracts, and refuses an overflow: with no negative key
/// there is none, so that is asked for too.
#[derive(Default)]
struct SortedLookup {
    /// Tables already checked. Held, so that the address cannot be reused.
    checked: Mutex<Vec<Value>>,
}

impl Kernel for SortedLookup {
    fn name(&self) -> &str {
        "sorted-lookup"
    }
    fn revision(&self) -> u32 {
        1
    }
    fn definition(&self) -> &str {
        "974eadcef3d90ff9f91edc90835a3d3b42704dc55ade525640c254ed5058b7e0"
    }
    fn class(&self) -> Class {
        Class::Exact
    }
    fn applies(&self, inputs: &[Value]) -> Result<(), String> {
        let [table, key] = inputs else {
            return Err("not two inputs".into());
        };
        if key.integer().map_err(|e| e.to_string())? < 0 {
            return Err("a negative key".into());
        }
        let mut checked = self.checked.lock().map_err(|e| e.to_string())?;
        if checked.iter().any(|t| Arc::ptr_eq(t, table)) {
            return Ok(());
        }
        let keys = table.as_i64().map_err(|e| e.to_string())?;
        if keys.first().is_some_and(|&k| k < 0) || !keys.is_sorted() {
            return Err("its keys are not sorted from 0 up".into());
        }
        checked.push(table.clone());
        Ok(())
    }
    fn run(&self, inputs: &[Value]) -> Result<Vec<Value>, ProgramError> {
        let (keys, key) = (inputs[0].as_i64()?, inputs[1].integer()?);
        let from = keys.partition_point(|&k| k < key);
        let to = from + keys[from..].partition_point(|&k| k == key);
        let found: Vec<i64> = (from as i64..to as i64).collect();
        Ok(vec![Arc::new(Tensor::i64s(&[found.len()], found)?)])
    }
}

fn open(root: &str) -> R<ProgramModel> {
    open_with(root, Kernels::none())
}

fn open_with(root: &str, kernels: Kernels) -> R<ProgramModel> {
    let container = ProgramContainer::open(Path::new(root), LIMITS)?;
    Ok(ProgramModel::open(
        Path::new(root),
        LIMITS,
        scores(&container),
        kernels,
    )?)
}

struct Trace {
    index: BufWriter<fs::File>,
    data: BufWriter<fs::File>,
}

impl Trace {
    fn put(&mut self, s: usize, t: usize, stage: &str, value: &Tensor) -> R<()> {
        let dtype = match &value.data {
            Data::F64(v) => {
                for x in v {
                    self.data.write_all(&x.to_le_bytes())?;
                }
                "f64"
            }
            Data::I64(v) => {
                for x in v {
                    self.data.write_all(&x.to_le_bytes())?;
                }
                "i64"
            }
            Data::F32(_) => return Err("the trace format has no f32".into()),
        };
        let count = value.len();
        writeln!(
            self.index,
            "{{\"s\":{s},\"t\":{t},\"n\":\"{stage}\",\"d\":\"{dtype}\",\"c\":{count}}}"
        )?;
        Ok(())
    }
}

/// The scores the session hands out must be the runtime's, bit for bit (S1).
fn same(stage: &str, session: &ProgramSession<'_>, scores: &Scores) -> R<()> {
    let Scores::F64(v) = scores else {
        return Err("not f64".into());
    };
    let inside = session.observed()[stage].as_f64()?;
    if v.iter()
        .map(|x| x.to_bits())
        .eq(inside.iter().map(|x| x.to_bits()))
    {
        Ok(())
    } else {
        Err("the session changed a score".into())
    }
}

fn run(root: &str, inputs: &str, out: &str, with_kernels: bool) -> R<()> {
    let mut kernels = Kernels::none();
    if with_kernels {
        kernels.add(Box::new(SortedLookup::default()))?;
    }
    let model = open_with(root, kernels)?;
    let mut ran: BTreeMap<String, usize> = BTreeMap::new();
    let inputs: Inputs = serde_json::from_value(json_file(inputs)?)?;
    fs::create_dir_all(out)?;
    let create = |name: &str| fs::File::create(Path::new(out).join(name)).map(BufWriter::new);
    let mut trace = Trace {
        index: create("index.jsonl")?,
        data: create("data.bin")?,
    };
    // the observed name of the value the last result is
    let name = scores(model.container());
    let observe = &model.container().admitted().program().observe;
    let is_it = |(_, path): &(&String, &String)| path.rsplit('/').next() == Some(name);
    let stage = observe
        .iter()
        .find(is_it)
        .ok_or("the scores are not observed")?
        .0;
    let mut positions = 0;
    for (s, sequence) in inputs.sequences.iter().enumerate() {
        let mut session = model.session(BUDGET)?;
        for t in 0..sequence.ids.len() {
            let out = match t {
                0 => session.before_any_token().cloned().ok_or("no begin")?,
                _ => session.step(sequence.ids[t - 1])?,
            };
            same(stage, &session, &out)?;
            for (stage, value) in session.observed() {
                trace.put(s, t, stage, value)?;
            }
            positions += 1;
        }
        for (definition, ways) in session.ran() {
            for (way, calls) in ways {
                *ran.entry(format!("{definition}: {way:?}")).or_default() += calls;
            }
        }
    }
    println!("{positions} positions; every distribution left the session with its own bits");
    for (way, calls) in ran {
        println!("  {calls:7} {way}");
    }
    Ok(())
}

#[derive(Deserialize)]
struct Change {
    seq: usize,
    label: String,
    #[serde(default)]
    overrides: Vec<Replace>,
    #[serde(default)]
    patches: Vec<Patch>,
}
#[derive(Deserialize)]
struct Replace {
    step: usize,
    stage: String,
    ints: Option<Vec<i64>>,
    reals: Option<Vec<String>>,
}
#[derive(Deserialize)]
struct Patch {
    operand: String,
    axis: usize,
    index: usize,
    reals: Vec<String>,
}

fn bits(text: &str) -> R<f64> {
    Ok(f64::from_bits(u64::from_str_radix(text, 16)?))
}

/// Replace a row or a column of a matrix.
fn patch(operands: &mut BTreeMap<String, Value>, p: &Patch) -> R<()> {
    let tensor = Arc::make_mut(operands.get_mut(&p.operand).ok_or("no such operand")?);
    let [rows, columns] = tensor.shape[..] else {
        return Err("a patch needs a matrix".into());
    };
    let Data::F64(data) = &mut tensor.data else {
        return Err("a patch needs f64".into());
    };
    if p.reals.len() != [columns, rows][p.axis] {
        return Err("a patch of another length".into());
    }
    for (i, x) in p.reals.iter().enumerate() {
        let at = match p.axis {
            0 => p.index * columns + i,
            _ => i * columns + p.index,
        };
        data[at] = bits(x)?;
    }
    Ok(())
}

/// Counterfactuals need the runtime itself: a session has no way to edit a
/// model.
fn changes(root: &str, inputs: &str, changes: &str, out: &str) -> R<()> {
    let model = open(root)?;
    let inputs: Inputs = serde_json::from_value(json_file(inputs)?)?;
    let changes: Vec<Change> = serde_json::from_value(json_file(changes)?)?;
    let admitted = model.container().admitted();
    let operands = model.container().operands()?;
    let kernels = Kernels::none();
    let mut answers = Vec::new();
    for change in &changes {
        let mut own = operands.clone();
        for p in &change.patches {
            patch(&mut own, p)?;
        }
        let mut machine = Machine::new(admitted, own, &kernels, BUDGET)?;
        for o in &change.overrides {
            let value = match (&o.ints, &o.reals) {
                (Some(v), None) => Tensor::i64s(&[v.len()], v.clone())?,
                (None, Some(v)) => {
                    let v: Vec<f64> = v.iter().map(|x| bits(x)).collect::<R<_>>()?;
                    Tensor::f64s(&[v.len()], v)?
                }
                _ => return Err("an override is ints or reals".into()),
            };
            machine.overrides.push(Override {
                step: o.step,
                path: admitted.program().observe[&o.stage].clone(),
                value: Arc::new(value),
            });
        }
        let ids = &inputs.sequences[change.seq].ids;
        let mut answer = Vec::new();
        for t in 0..ids.len() {
            machine.feed(t.checked_sub(1).map(|i| ids[i] as usize))?;
            let logp = machine.observed()["logp"].as_f64()?[ids[t] as usize];
            answer.push(format!("{:016x}", logp.to_bits()));
        }
        if machine.fired != change.overrides.len() {
            return Err(format!("{}: an override did not apply", change.label).into());
        }
        answers.push(answer);
    }
    fs::write(out, serde_json::to_vec(&answers)?)?;
    Ok(())
}

/// Save at every position of one sequence, restore into a new session, and
/// require every later score bit for bit.
fn resume(root: &str, inputs: &str, other: Option<&str>) -> R<()> {
    let model = open(root)?;
    let inputs: Inputs = serde_json::from_value(json_file(inputs)?)?;
    let length = |s: &&Sequence| s.ids.len();
    let sequence = inputs
        .sequences
        .iter()
        .max_by_key(length)
        .ok_or("no input")?;
    let mut whole = model.session(BUDGET)?;
    let mut saved = vec![whole.save()];
    let mut scores = Vec::new();
    for &id in &sequence.ids {
        scores.push(whole.step(id)?);
        saved.push(whole.save());
    }
    for (at, saved) in saved.iter().enumerate() {
        let mut session = model.session(BUDGET)?;
        session.resume(saved)?;
        for (i, &id) in sequence.ids.iter().enumerate().skip(at) {
            let (Scores::F64(a), Scores::F64(b)) = (session.step(id)?, &scores[i]) else {
                return Err("not f64".into());
            };
            if !a
                .iter()
                .map(|x| x.to_bits())
                .eq(b.iter().map(|x| x.to_bits()))
            {
                return Err(format!("resumed at {at}, position {i} differs").into());
            }
        }
    }
    println!(
        "resumed at {} positions, every later score bit-identical",
        saved.len()
    );
    if let Some(other) = other {
        let other = open(other)?;
        match other.session(BUDGET)?.resume(&saved[0]) {
            Ok(()) => return Err("another model accepted it".into()),
            Err(e) => println!("another model: {e}"),
        }
    }
    Ok(())
}

/// The lookup's definition, as the container holds it, over small tables: the
/// kernel must run only where it is right, and the answer or the refusal must
/// be the definition's every time.
fn lookup(root: &str) -> R<()> {
    let container = ProgramContainer::open(Path::new(root), LIMITS)?;
    let find = &container.admitted().program().definitions["find"];
    let past = (1i64 << 53) + 1;
    let cases: [(&str, Vec<i64>, i64, bool); 12] = [
        ("several rows", vec![0, 3, 3, 3, 9], 3, true),
        ("first and last", vec![0, 0, 9], 9, true),
        ("absent, inside", vec![0, 3, 9], 4, true),
        ("absent, above", vec![0, 3, 9], 10, true),
        ("an empty table", vec![], 4, true),
        ("next to 2^53", vec![past - 1, past, past + 1], past, true),
        ("the largest key", vec![0, i64::MAX], i64::MAX, true),
        ("keys out of order", vec![3, 9, 3], 3, false),
        ("keys in reverse", vec![9, 3, 0], 9, false),
        ("a negative stored key", vec![-1, 3], 3, false),
        ("a negative key asked for", vec![0, 3], -3, false),
        ("a difference that overflows", vec![i64::MIN, 3], 3, false),
    ];
    for (what, table, key, expected) in cases {
        let declaration = json!({
            "program": {
                "definitions": {"another name": find},
                "entries": {"step": {
                    "input": {"name": "x", "below": 1},
                    "body": [
                        {"let": ["k"], "op": "take", "axis": 0, "in": ["@wanted", "x"]},
                        {"let": ["y"], "op": "call", "def": "another name", "in": ["@table", "k"]}
                    ],
                    "returns": ["y"]
                }}
            },
            "numerics": {"order": "ascending", "authority": "the definition", "tolerance": "0"},
            "operands": {"table": {"dtype": "i64", "shape": [table.len()]},
                         "wanted": {"dtype": "i64", "shape": [1]}}
        });
        let admitted = admit(serde_json::from_value(declaration)?, LIMITS)?;
        let mut answers = Vec::new();
        let mut used = false;
        for with in [false, true] {
            let mut kernels = Kernels::none();
            if with {
                kernels.add(Box::new(SortedLookup::default()))?;
            }
            let operands = BTreeMap::from([
                (
                    "table".to_string(),
                    Arc::new(Tensor::i64s(&[table.len()], table.clone())?),
                ),
                (
                    "wanted".to_string(),
                    Arc::new(Tensor::i64s(&[1], vec![key])?),
                ),
            ]);
            let mut machine = Machine::new(&admitted, operands, &kernels, BUDGET)?;
            let out = machine
                .feed(Some(0))
                .map(|v| v[0].as_i64().map(<[i64]>::to_vec));
            answers.push(match out {
                Ok(v) => format!("{:?}", v?),
                Err(e) => format!("refused: {e}"),
            });
            let ways = machine.ran()["another name"].keys();
            used |= ways.into_iter().any(|w| matches!(w, Ran::Kernel(_)));
            if with {
                println!(
                    "  {what}: {} {:?}",
                    answers[1],
                    machine.ran()["another name"]
                );
            }
        }
        if answers[0] != answers[1] || used != expected {
            return Err(format!("{what}: {answers:?}, kernel used: {used}").into());
        }
    }
    println!("lookup controls PASS: 12 tables, always the definition's own answer");
    Ok(())
}

fn main() -> R<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["import", from, to] => import(from, to),
        ["inspect", root] => {
            let container = ProgramContainer::open(Path::new(root), LIMITS)?;
            println!("{}", serde_json::to_string_pretty(&container.inspect())?);
            Ok(())
        }
        ["verify", root] => {
            let container = ProgramContainer::open(Path::new(root), LIMITS)?;
            container.verify()?;
            println!("verified {}", container.model_id());
            Ok(())
        }
        ["run", root, inputs, out] => run(root, inputs, out, false),
        ["run", root, inputs, out, "--kernels"] => run(root, inputs, out, true),
        ["changes", root, inputs, list, out] => changes(root, inputs, list, out),
        ["lookup", root] => lookup(root),
        ["resume", root, inputs] => resume(root, inputs, None),
        ["resume", root, inputs, other] => resume(root, inputs, Some(other)),
        _ => Err("see the top of this file for the commands".into()),
    }
}
