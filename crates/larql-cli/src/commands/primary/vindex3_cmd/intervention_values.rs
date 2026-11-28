//! `vindex3 observe --intervene` value-row entries and `--capture-values`
//! (V3-INTERVENE-3): the declaration form that changes what one source
//! position supplies to one KV head, and the capture file that carries a
//! donor's V row with its run identity and hash.
//!
//! A value-row ENTRY names `layer`, `kv_head` (instead of `site` or
//! `head`), `positions` (the SOURCE positions whose cached row changes)
//! and a `kind`: `zero`, or `replace` with a `vector` that is a literal
//! or a reference `{file, layer, kv_head, position}` into a value capture
//! file. An optional `sha256` is checked against the bytes.

use std::path::{Path, PathBuf};

use larql_vindex::format::vindex3::opplan::exec::intervene::{vector_sha256, VectorProvenance};
use larql_vindex::format::vindex3::opplan::exec::intervene_values::{
    ValueRowCapture, ValueRowIntervention,
};
use serde::{Deserialize, Serialize};

use super::intervention::{Declared, VectorSource};

type BoxErr = Box<dyn std::error::Error>;

/// A reference into a value capture file.
#[derive(Debug, Clone, Deserialize)]
pub struct ValueCapturedRef {
    pub file: PathBuf,
    pub layer: usize,
    pub kv_head: usize,
    pub position: usize,
}

/// What `--capture-values-out` writes.
#[derive(Debug, Serialize, Deserialize)]
pub struct ValueCaptureFile {
    pub run_id: String,
    pub captures: Vec<ValueCaptureEntry>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ValueCaptureEntry {
    pub layer: usize,
    pub kv_head: usize,
    pub position: usize,
    pub sha256: String,
    pub values: Vec<f32>,
}

/// Resolve one value-row entry. The caller matched on `kv_head`.
pub fn resolve_value(entry: &Declared, base: &Path) -> Result<ValueRowIntervention, BoxErr> {
    let kv_head = entry.kv_head.expect("caller matched on Some(kv_head)");
    let positions = entry.positions.iter().copied();
    if entry.factor.is_some() {
        return Err("a value-row intervention carries no `factor`".into());
    }
    match entry.kind.as_str() {
        "zero" => {
            if entry.vector.is_some() {
                return Err("a `zero` value-row intervention carries no vector".into());
            }
            Ok(ValueRowIntervention::zero(entry.layer, kv_head, positions)?)
        }
        "replace" => {
            let (vector, provenance) = match entry.vector.as_ref() {
                None => return Err("a `replace` value-row intervention needs a `vector`".into()),
                Some(VectorSource::Literal(values)) => {
                    let sha256 = vector_sha256(values);
                    (values.clone(), VectorProvenance::Literal { sha256 })
                }
                Some(VectorSource::CapturedValue(reference)) => {
                    let (run_id, values) = read_value_capture(reference, base)?;
                    let sha256 = vector_sha256(&values);
                    (
                        values,
                        VectorProvenance::CapturedValue {
                            run_id,
                            layer: reference.layer,
                            kv_head: reference.kv_head,
                            position: reference.position,
                            sha256,
                        },
                    )
                }
                Some(_) => {
                    return Err(format!(
                        "layer {} value-row entry's vector references a carrier or head capture; \
                         value-row entries need a value capture (`kv_head` on the reference)",
                        entry.layer
                    )
                    .into())
                }
            };
            if let Some(declared) = &entry.sha256 {
                if declared != provenance.sha256() {
                    return Err(format!(
                        "the declaration claims sha256 {declared} for the vector at layer {} kv \
                         head {kv_head} but its bytes hash to {}",
                        entry.layer,
                        provenance.sha256()
                    )
                    .into());
                }
            }
            Ok(ValueRowIntervention::replace(
                entry.layer,
                kv_head,
                positions,
                vector,
                provenance,
            )?)
        }
        other => Err(format!(
            "unknown value-row intervention kind `{other}`: expected `zero` or `replace`"
        )
        .into()),
    }
}

/// The run id and the row a value capture file holds at an address, with
/// the stored hash verified against the stored bytes.
pub fn read_value_capture(
    reference: &ValueCapturedRef,
    base: &Path,
) -> Result<(String, Vec<f32>), BoxErr> {
    let path = if reference.file.is_absolute() {
        reference.file.clone()
    } else {
        base.join(&reference.file)
    };
    let text = std::fs::read_to_string(&path)
        .map_err(|e| format!("cannot read the value capture file {}: {e}", path.display()))?;
    let file: ValueCaptureFile = serde_json::from_str(&text).map_err(|e| {
        format!(
            "the value capture file {} does not parse: {e}",
            path.display()
        )
    })?;
    let entry = file
        .captures
        .iter()
        .find(|c| {
            c.layer == reference.layer
                && c.kv_head == reference.kv_head
                && c.position == reference.position
        })
        .ok_or_else(|| {
            format!(
                "the value capture file {} holds nothing at layer {} kv head {} position {}",
                path.display(),
                reference.layer,
                reference.kv_head,
                reference.position
            )
        })?;
    let actual = vector_sha256(&entry.values);
    if actual != entry.sha256 {
        return Err(format!(
            "the value capture file {} is not what it says: the row at layer {} kv head {} \
             position {} hashes to {actual}, the file claims {}",
            path.display(),
            entry.layer,
            entry.kv_head,
            entry.position,
            entry.sha256
        )
        .into());
    }
    Ok((file.run_id, entry.values.clone()))
}

/// Write every captured value-row address. An address declared for
/// capture and never reached is a refusal, not a silently shorter file.
pub fn write_value_capture(
    path: &Path,
    run_id: &str,
    capture: &ValueRowCapture,
    addresses: &[(usize, usize, usize)],
) -> Result<(), BoxErr> {
    let mut captures = Vec::with_capacity(addresses.len());
    let mut missing = Vec::new();
    for &(layer, kv_head, position) in addresses {
        match capture.get(layer, kv_head, position) {
            Some(values) => captures.push(ValueCaptureEntry {
                layer,
                kv_head,
                position,
                sha256: vector_sha256(values),
                values: values.to_vec(),
            }),
            None => missing.push(format!("{layer}:{kv_head}:{position}")),
        }
    }
    if !missing.is_empty() {
        return Err(format!(
            "value capture declared at {} but the run never reached it",
            missing.join(", ")
        )
        .into());
    }
    let file = ValueCaptureFile {
        run_id: run_id.to_string(),
        captures,
    };
    std::fs::write(path, serde_json::to_string(&file)?)?;
    Ok(())
}
