//! Tokenise a frozen comparison's prompts and passage once, with the code
//! `larql run` uses, so that every engine compared reads the same ids.
//!
//!     LARQL_NO_DEFAULT_SYSTEM=1 cargo run -p larql-demos --example \
//!         oracle_token_bank -- FREEZE.json PASSAGE.txt OUT.json NAME=DIR ...
//!
//! Each `DIR` holds one pinned checkpoint's tokenizer files and config; no
//! weights are read. The prompts, the passage's hash, its longest length and
//! the tokenizers' hashes come from `FREEZE.json`, and a file that differs
//! from its pin is refused. The passage is encoded once with BOS and
//! truncated.

use std::error::Error;
use std::path::Path;

use larql_inference::chat::{render_conversation, ChatTurn};
use larql_inference::vindex3::{declared_prompt_bos, encode_raw_prompt};
use larql_vindex::format::load::load_vindex_tokenizer;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

const TOKENIZER: &str = "tokenizer.json";
const CONFIG: &str = "config.json";
const NO_DEFAULT_SYSTEM: &str = "LARQL_NO_DEFAULT_SYSTEM";

type Outcome<T> = Result<T, Box<dyn Error>>;

fn sha256(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn ids_sha256(ids: &[u32]) -> String {
    let bytes: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
    sha256(&bytes)
}

fn text<'a>(value: &'a Value, pointer: &str) -> Outcome<&'a str> {
    let found = value.pointer(pointer).and_then(Value::as_str);
    found.ok_or_else(|| format!("the freeze has no string at {pointer}").into())
}

/// The file's bytes, refused unless they hash to `pinned`.
fn pinned(path: &Path, pinned: &str) -> Outcome<Vec<u8>> {
    let bytes = std::fs::read(path)?;
    let found = sha256(&bytes);
    if found != pinned {
        return Err(format!("{} is {found}, pinned {pinned}", path.display()).into());
    }
    Ok(bytes)
}

fn sequence(ids: &[u32]) -> Value {
    json!({ "count": ids.len(), "ids_sha256_u32le": ids_sha256(ids), "ids": ids })
}

fn bank(freeze: &Value, passage: &str, name: &str, dir: &Path) -> Outcome<Value> {
    let escaped = name.replace('/', "~1");
    let pin = format!("/pins/checkpoints/{escaped}");
    let tokenizer_pin = text(freeze, &format!("{pin}/tokenizer.json_lfs_sha256"))?;
    pinned(&dir.join(TOKENIZER), tokenizer_pin)?;
    let tokenizer = load_vindex_tokenizer(dir)?;
    let config: Value = serde_json::from_slice(&std::fs::read(dir.join(CONFIG))?)?;
    let family = larql_models::detect_from_json(&config).family().to_string();

    let prompts = freeze.pointer("/test_cases/prompt_bank_chat/prompts");
    let prompts = prompts.and_then(Value::as_array).ok_or("no prompts")?;
    let mut chat = Vec::new();
    for prompt in prompts {
        let prompt = prompt.as_str().ok_or("a prompt is not a string")?;
        let rendered = render_conversation(dir, &family, &[ChatTurn::user(prompt)])?;
        if !rendered.templated() {
            return Err(format!("{name} rendered no chat template").into());
        }
        let ids = rendered.encode(&tokenizer, None)?;
        let mut entry = sequence(&ids);
        entry["prompt"] = json!(prompt);
        entry["rendered"] = json!(rendered.prompt);
        chat.push(entry);
    }

    let lengths = freeze.pointer("/test_cases/long_sequences/fresh_prefill_lengths");
    let lengths = lengths.and_then(Value::as_array).ok_or("no lengths")?;
    let longest = lengths.iter().filter_map(Value::as_u64).max();
    let longest = usize::try_from(longest.ok_or("no longest length")?)?;
    let bos = declared_prompt_bos(dir).ok_or("the checkpoint declares no BOS")?;
    let mut ids = encode_raw_prompt(&tokenizer, passage, Some(bos))?;
    if ids.first() != Some(&bos) || ids.len() < longest {
        return Err(format!("the passage gives {} ids, of {longest}", ids.len()).into());
    }
    ids.truncate(longest);
    Ok(json!({
        "revision": text(freeze, &format!("{pin}/revision"))?,
        "tokenizer_sha256": tokenizer_pin,
        "chat": chat,
        "passage": sequence(&ids),
    }))
}

fn main() -> Outcome<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [freeze_path, passage_path, out, models @ ..] = args.as_slice() else {
        return Err("usage: FREEZE.json PASSAGE.txt OUT.json NAME=DIR ...".into());
    };
    if std::env::var_os(NO_DEFAULT_SYSTEM).is_none() {
        return Err(format!("set {NO_DEFAULT_SYSTEM}=1: a prompt is one user turn").into());
    }
    let freeze_bytes = std::fs::read(freeze_path)?;
    let freeze: Value = serde_json::from_slice(&freeze_bytes)?;
    let passage_pin = text(&freeze, "/pins/text_source_for_long_sequences/sha256")?;
    let passage = String::from_utf8(pinned(Path::new(passage_path), passage_pin)?)?;
    let mut banks = serde_json::Map::new();
    for model in models {
        let (name, dir) = model.split_once('=').ok_or("a model is NAME=DIR")?;
        let bank = bank(&freeze, &passage, name, Path::new(dir))?;
        banks.insert(name.to_string(), bank);
    }
    let document = json!({
        "authority": "These ids, not a runtime tokenisation, are what every engine compared reads.",
        "written_by": "crates/larql-demos/examples/inference/oracle_token_bank.rs",
        "freeze_sha256": sha256(&freeze_bytes),
        "harness_version": text(&freeze, "/pins/harness_version")?,
        "passage_sha256": passage_pin,
        "models": banks,
    });
    std::fs::write(out, serde_json::to_string_pretty(&document)? + "\n")?;
    println!("wrote {out}");
    Ok(())
}
