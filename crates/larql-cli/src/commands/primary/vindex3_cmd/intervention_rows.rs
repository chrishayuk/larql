//! `vindex3 observe --intervene` cache-row entries and `--capture-values`
//! / `--capture-keys` (V3-INTERVENE-3/4): the declaration form that
//! changes what one source position leaves in the KV cache for one KV
//! head, its V row or its K row, and the capture file that carries a
//! donor's row with its run identity and hash.
//!
//! A cache-row ENTRY names `layer`, `kv_head` (instead of `site` or
//! `head`), an optional `row` (`value`, the default, or `key`),
//! `positions` (the SOURCE positions whose cached row changes) and a
//! `kind`: `zero`, or `replace` with a `vector` that is a literal or a
//! reference `{file, layer, kv_head, position[, row]}` into a cache-row
//! capture file. An optional `sha256` is checked against the bytes. A
//! captured key is placed only where it was captured (V3-INTERVENE-4, K3).

use std::path::{Path, PathBuf};

use larql_vindex::format::vindex3::opplan::exec::intervene::{vector_sha256, VectorProvenance};
use larql_vindex::format::vindex3::opplan::exec::intervene_rows::{
    CacheRow, CacheRowAddress, CacheRowCapture, CacheRowIntervention,
};
use serde::{Deserialize, Serialize};

use super::intervention::{Declared, VectorSource};

type BoxErr = Box<dyn std::error::Error>;

/// The row a declaration, reference or capture entry names; `value` when absent.
pub fn row(name: Option<&str>) -> Result<CacheRow, BoxErr> {
    match name.unwrap_or("value") {
        "value" => Ok(CacheRow::Value),
        "key" => Ok(CacheRow::Key),
        other => Err(format!("unknown cache row `{other}`: expected `value` or `key`").into()),
    }
}

fn value_row() -> String {
    CacheRow::Value.name().to_string()
}

/// A reference into a cache-row capture file.
#[derive(Debug, Clone, Deserialize)]
pub struct CacheRowCapturedRef {
    pub file: PathBuf,
    pub layer: usize,
    pub kv_head: usize,
    pub position: usize,
    #[serde(default)]
    pub row: Option<String>,
}

/// What `--capture-values-out` and `--capture-keys-out` write.
#[derive(Debug, Serialize, Deserialize)]
pub struct CacheRowCaptureFile {
    pub run_id: String,
    pub captures: Vec<CacheRowCaptureEntry>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct CacheRowCaptureEntry {
    #[serde(default = "value_row")]
    pub row: String,
    pub layer: usize,
    pub kv_head: usize,
    pub position: usize,
    pub sha256: String,
    pub values: Vec<f32>,
}

/// Resolve one cache-row entry. The caller matched on `kv_head`.
pub fn resolve_cache_row(entry: &Declared, base: &Path) -> Result<CacheRowIntervention, BoxErr> {
    let kv_head = entry.kv_head.expect("caller matched on Some(kv_head)");
    let which = row(entry.row.as_deref())?;
    let positions = entry.positions.iter().copied();
    if entry.factor.is_some() {
        return Err("a cache-row intervention carries no `factor`".into());
    }
    match entry.kind.as_str() {
        "zero" => {
            if entry.vector.is_some() {
                return Err("a `zero` cache-row intervention carries no vector".into());
            }
            Ok(CacheRowIntervention::zero(
                which,
                entry.layer,
                kv_head,
                positions,
            )?)
        }
        "replace" => {
            let (vector, provenance) = match entry.vector.as_ref() {
                None => return Err("a `replace` cache-row intervention needs a `vector`".into()),
                Some(VectorSource::Literal(values)) => {
                    let sha256 = vector_sha256(values);
                    (values.clone(), VectorProvenance::Literal { sha256 })
                }
                Some(VectorSource::CapturedCacheRow(reference)) => {
                    let (run_id, values) = read_cache_row_capture(reference, base)?;
                    let sha256 = vector_sha256(&values);
                    (
                        values,
                        VectorProvenance::CapturedCacheRow {
                            row: row(reference.row.as_deref())?,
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
                        "layer {} cache-row entry's vector references a carrier or head capture; \
                         cache-row entries need a cache-row capture (`kv_head` on the reference)",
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
            Ok(CacheRowIntervention::replace(
                which,
                entry.layer,
                kv_head,
                positions,
                vector,
                provenance,
            )?)
        }
        other => Err(format!(
            "unknown cache-row intervention kind `{other}`: expected `zero` or `replace`"
        )
        .into()),
    }
}

/// The run id and the row a capture file holds at an address, with the
/// stored hash verified against the stored bytes.
pub fn read_cache_row_capture(
    reference: &CacheRowCapturedRef,
    base: &Path,
) -> Result<(String, Vec<f32>), BoxErr> {
    let which = row(reference.row.as_deref())?;
    let path = if reference.file.is_absolute() {
        reference.file.clone()
    } else {
        base.join(&reference.file)
    };
    let text = std::fs::read_to_string(&path).map_err(|e| {
        format!(
            "cannot read the cache-row capture file {}: {e}",
            path.display()
        )
    })?;
    let file: CacheRowCaptureFile = serde_json::from_str(&text).map_err(|e| {
        format!(
            "the cache-row capture file {} does not parse: {e}",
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
                && c.row == which.name()
        })
        .ok_or_else(|| {
            format!(
                "the cache-row capture file {} holds no {} row at layer {} kv head {} position {}",
                path.display(),
                which.name(),
                reference.layer,
                reference.kv_head,
                reference.position
            )
        })?;
    let actual = vector_sha256(&entry.values);
    if actual != entry.sha256 {
        return Err(format!(
            "the cache-row capture file {} is not what it says: the {} row at layer {} kv head \
             {} position {} hashes to {actual}, the file claims {}",
            path.display(),
            entry.row,
            entry.layer,
            entry.kv_head,
            entry.position,
            entry.sha256
        )
        .into());
    }
    Ok((file.run_id, entry.values.clone()))
}

/// Write every captured address. An address declared for capture and
/// never reached is a refusal, not a silently shorter file.
pub fn write_cache_row_capture(
    path: &Path,
    run_id: &str,
    capture: &CacheRowCapture,
    addresses: &[CacheRowAddress],
) -> Result<(), BoxErr> {
    let mut captures = Vec::with_capacity(addresses.len());
    let mut missing = Vec::new();
    for &address in addresses {
        let (which, layer, kv_head, position) = address;
        match capture.get(address) {
            Some(values) => captures.push(CacheRowCaptureEntry {
                row: which.name().to_string(),
                layer,
                kv_head,
                position,
                sha256: vector_sha256(values),
                values: values.to_vec(),
            }),
            None => missing.push(format!("{} {layer}:{kv_head}:{position}", which.name())),
        }
    }
    if !missing.is_empty() {
        return Err(format!(
            "cache-row capture declared at {} but the run never reached it",
            missing.join(", ")
        )
        .into());
    }
    let file = CacheRowCaptureFile {
        run_id: run_id.to_string(),
        captures,
    };
    std::fs::write(path, serde_json::to_string(&file)?)?;
    Ok(())
}
