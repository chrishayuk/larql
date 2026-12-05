//! The cache-row capture file (V3-INTERVENE-3/4): what `vindex3 observe
//! --capture-values-out` / `--capture-keys-out` and LQL's `EXPORT CAPTURE`
//! write, and what a declaration's `{file, layer, kv_head, position[, row]}`
//! reference and LQL's `IMPORT CAPTURE` read: the run id and, per captured
//! address, the row, its hash and its values.
//!
//! One definition, so a file one front-end writes is a file the other reads.

use serde::{Deserialize, Serialize};

use super::intervene::vector_sha256;
use super::intervene_rows::{CacheRow, CacheRowAddress, CacheRowCapture};

fn value_row() -> String {
    CacheRow::Value.name().to_string()
}

/// A cache-row capture file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CacheRowCaptureFile {
    pub run_id: String,
    pub captures: Vec<CacheRowCaptureEntry>,
}

/// One captured row. `row` is `value` when a file omits it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CacheRowCaptureEntry {
    #[serde(default = "value_row")]
    pub row: String,
    pub layer: usize,
    pub kv_head: usize,
    pub position: usize,
    pub sha256: String,
    pub values: Vec<f32>,
}

impl CacheRowCaptureEntry {
    /// The entry for `values` captured at `address`, its hash computed here.
    pub fn new(address: CacheRowAddress, values: &[f32]) -> Self {
        let (row, layer, kv_head, position) = address;
        Self {
            row: row.name().to_string(),
            layer,
            kv_head,
            position,
            sha256: vector_sha256(values),
            values: values.to_vec(),
        }
    }

    /// Whether the stored values hash to the stored `sha256`.
    pub fn hash_holds(&self) -> bool {
        vector_sha256(&self.values) == self.sha256
    }
}

impl CacheRowCaptureFile {
    /// The file for every address in `addresses`, in order, or the
    /// addresses the run never reached (`<row> layer:kv_head:position`):
    /// a capture declared and not reached is a refusal, never a shorter file.
    pub fn from_capture(
        run_id: &str,
        capture: &CacheRowCapture,
        addresses: &[CacheRowAddress],
    ) -> Result<Self, Vec<String>> {
        let mut captures = Vec::with_capacity(addresses.len());
        let mut missing = Vec::new();
        for &address in addresses {
            match capture.get(address) {
                Some(values) => captures.push(CacheRowCaptureEntry::new(address, values)),
                None => {
                    let (row, layer, kv_head, position) = address;
                    missing.push(format!("{} {layer}:{kv_head}:{position}", row.name()));
                }
            }
        }
        if missing.is_empty() {
            Ok(Self {
                run_id: run_id.to_string(),
                captures,
            })
        } else {
            Err(missing)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_entry_hashes_its_values_and_a_missing_row_field_reads_as_value() {
        let entry = CacheRowCaptureEntry::new((CacheRow::Key, 1, 2, 3), &[0.5, -1.0]);
        assert!(entry.hash_holds());
        assert_eq!(entry.row, "key");
        let mut wrong = entry.clone();
        wrong.values[0] = 0.25;
        assert!(!wrong.hash_holds());
        let text = r#"{"run_id":"r","captures":[{"layer":0,"kv_head":0,"position":0,"sha256":"x","values":[]}]}"#;
        let file: CacheRowCaptureFile = serde_json::from_str(text).unwrap();
        assert_eq!(file.captures[0].row, "value");
    }

    #[test]
    fn an_address_never_reached_is_named_not_dropped() {
        let capture = CacheRowCapture::at([(CacheRow::Value, 0, 1, 2)]);
        let missing =
            CacheRowCaptureFile::from_capture("r", &capture, &[(CacheRow::Value, 0, 1, 2)])
                .unwrap_err();
        assert_eq!(missing, vec!["value 0:1:2".to_string()]);
        let empty = CacheRowCaptureFile::from_capture("r", &capture, &[]).unwrap();
        assert!(empty.captures.is_empty());
    }
}
