//! Streaming-extract checkpoint — lets `build_vindex_streaming` skip
//! phases that already completed in a previous run.
//!
//! Today's contract is **phase-level**: each phase (`gate`,
//! `down_meta`, `weights`, `q4k_weights`) marks itself complete at
//! the end. On resume the extract loop checks the checkpoint and
//! short-circuits any phase already marked done.
//!
//! Layer-level resume (skip individual finished layers within a
//! still-incomplete phase) is a future enhancement — it requires
//! mid-phase file truncation to the last clean layer boundary plus a
//! per-layer manifest of byte offsets, which is more delicate than a
//! phase flag.
//!
//! # File
//! Stored at `<output_dir>/.extract_checkpoint.json`. Atomic write
//! via `<file>.tmp` rename. Removed by `Checkpoint::clear` once the
//! whole extract succeeds — its presence in the output dir means a
//! previous run was interrupted.

use std::io::Write;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::config::dtype::StorageDtype;
use crate::config::types::QuantFormat;
use crate::config::VindexLayerInfo;
use crate::error::VindexError;
use crate::format::weights::{DownProjFormat, KquantWriteOptions, WriteWeightsOptions};
use crate::ExtractLevel;

/// Checkpoint filename inside the output directory. Hidden so it
/// doesn't clutter `ls` and so HF / vindex-loader code doesn't try to
/// upload it.
pub const CHECKPOINT_FILE: &str = ".extract_checkpoint.json";

/// Set of phases the streaming extractor runs. Phase order matters
/// for resume — completing a later phase implies all earlier phases
/// completed in the run that produced the checkpoint.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExtractPhase {
    /// `gate_vectors.bin` write.
    Gate,
    /// `down_meta.bin` write.
    DownMeta,
    /// `attn_weights.bin` / `up_weights.bin` / `down_weights.bin` /
    /// `norms.bin` / `lm_head.bin` (f32 path).
    Weights,
    /// `attn_weights_kquant.bin` + `interleaved_kquant.bin` (k-quant path).
    Q4kWeights,
}

/// Every option that changes the bytes an extraction writes.
///
/// A finished phase may only be reused by a run that would have produced the
/// same file, so all of these are recorded and all of them are compared.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExtractOptions {
    pub level: ExtractLevel,
    pub dtype: StorageDtype,
    pub quant: QuantFormat,
    pub down_top_k: usize,
    pub summary_features_per_expert: usize,
    pub drop_gate_vectors: bool,
    pub ffn_compact: bool,
    pub skip_attn: bool,
    pub skip_ffn: bool,
    pub down_q4k: bool,
    pub feature_major_down: bool,
}

impl ExtractOptions {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        level: ExtractLevel,
        dtype: StorageDtype,
        quant: QuantFormat,
        down_top_k: usize,
        summary_features_per_expert: usize,
        drop_gate_vectors: bool,
        weights: &WriteWeightsOptions,
        kquant: &KquantWriteOptions,
    ) -> Self {
        Self {
            level,
            dtype,
            quant,
            down_top_k,
            summary_features_per_expert,
            drop_gate_vectors,
            ffn_compact: weights.ffn_compact,
            skip_attn: weights.skip_attn,
            skip_ffn: weights.skip_ffn,
            down_q4k: kquant.down_proj == DownProjFormat::Q4K,
            feature_major_down: kquant.feature_major_down,
        }
    }
}

/// On-disk checkpoint format.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Checkpoint {
    /// Format version — bump when the JSON shape changes
    /// incompatibly.
    pub version: u32,
    /// Source model directory captured at extract start. If the
    /// checkpoint's `model_dir` differs from the resume run's
    /// `model_dir`, the checkpoint is silently invalidated (callers
    /// are extracting from a different source).
    #[serde(default)]
    pub model_dir: String,
    /// Source model name (`config.json#model_name`).
    #[serde(default)]
    pub model_name: String,
    /// Total layer count of the model — sanity check.
    #[serde(default)]
    pub num_layers: usize,
    /// Options of the run that wrote this. `None` in a checkpoint from
    /// before they were recorded, which therefore matches no run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub options: Option<ExtractOptions>,
    /// Phases marked complete by the previous run.
    #[serde(default)]
    pub completed: Vec<ExtractPhase>,
    /// ISO 8601 timestamp of the last update.
    #[serde(default)]
    pub last_update: String,
    /// Per-layer info captured during the gate phase. Persisted so a
    /// resume run can skip the gate loop and still produce the
    /// correct `index.json` `layers` array. Populated by
    /// `mark_gate_complete`; left `None` until the gate phase
    /// finishes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gate_layer_infos: Option<Vec<VindexLayerInfo>>,
}

impl Checkpoint {
    /// Try to load a checkpoint from `<output_dir>/.extract_checkpoint.json`.
    /// Returns `Ok(None)` if no checkpoint is present (fresh run);
    /// `Ok(Some(...))` if one was found; `Err` only on actual parse
    /// failures (corrupted JSON in an existing file).
    pub fn load(output_dir: &Path) -> Result<Option<Self>, VindexError> {
        let path = checkpoint_path(output_dir);
        if !path.exists() {
            return Ok(None);
        }
        let text = std::fs::read_to_string(&path)?;
        let cp: Checkpoint = serde_json::from_str(&text)
            .map_err(|e| VindexError::Parse(format!("checkpoint at {}: {e}", path.display())))?;
        Ok(Some(cp))
    }

    /// Save atomically (`*.tmp` + rename).
    pub fn save(&self, output_dir: &Path) -> Result<(), VindexError> {
        let path = checkpoint_path(output_dir);
        let tmp_path = path.with_extension("json.tmp");
        let json =
            serde_json::to_string_pretty(self).map_err(|e| VindexError::Parse(e.to_string()))?;
        let mut f = std::fs::File::create(&tmp_path)?;
        f.write_all(json.as_bytes())?;
        f.sync_all()?;
        drop(f);
        std::fs::rename(&tmp_path, &path)?;
        Ok(())
    }

    /// Remove the checkpoint file. Call after the whole extract
    /// succeeds so the next run treats the output dir as a finished
    /// vindex, not a half-finished one.
    pub fn clear(output_dir: &Path) -> Result<(), VindexError> {
        let path = checkpoint_path(output_dir);
        if path.exists() {
            std::fs::remove_file(path)?;
        }
        Ok(())
    }

    /// Mark `phase` complete and persist.
    pub fn mark(&mut self, phase: ExtractPhase, output_dir: &Path) -> Result<(), VindexError> {
        if !self.completed.contains(&phase) {
            self.completed.push(phase);
        }
        self.last_update = current_iso8601();
        self.save(output_dir)
    }

    /// Mark the gate phase complete and persist the `layer_infos`
    /// vector. The skip-on-resume path uses the persisted infos to
    /// rebuild the final `index.json` without re-running the gate
    /// loop.
    pub fn mark_gate_complete(
        &mut self,
        layer_infos: Vec<VindexLayerInfo>,
        output_dir: &Path,
    ) -> Result<(), VindexError> {
        self.gate_layer_infos = Some(layer_infos);
        self.mark(ExtractPhase::Gate, output_dir)
    }

    /// Whether `phase` was completed in a prior run.
    pub fn is_complete(&self, phase: ExtractPhase) -> bool {
        self.completed.contains(&phase)
    }

    /// Construct a fresh checkpoint at the start of an extract run.
    pub fn fresh(
        model_dir: &Path,
        model_name: &str,
        num_layers: usize,
        options: ExtractOptions,
    ) -> Self {
        Self {
            version: 1,
            model_dir: model_dir.display().to_string(),
            model_name: model_name.to_string(),
            num_layers,
            options: Some(options),
            completed: Vec::new(),
            last_update: current_iso8601(),
            gate_layer_infos: None,
        }
    }

    /// Decide whether a previously-loaded checkpoint is **valid for
    /// resume** in the current run. Validation rules:
    /// - same `model_dir` (re-extracting from a different source =
    ///   start fresh)
    /// - same `model_name`
    /// - same `num_layers`
    /// - same [`ExtractOptions`], all recorded
    /// - version matches
    ///
    /// On mismatch, returns `false` — caller should delete the
    /// stale checkpoint and start a fresh run.
    pub fn is_compatible_with(
        &self,
        model_dir: &Path,
        model_name: &str,
        num_layers: usize,
        options: &ExtractOptions,
    ) -> bool {
        self.version == 1
            && self.model_dir == model_dir.display().to_string()
            && self.model_name == model_name
            && self.num_layers == num_layers
            && self.options.as_ref() == Some(options)
    }
}

fn checkpoint_path(output_dir: &Path) -> PathBuf {
    output_dir.join(CHECKPOINT_FILE)
}

fn current_iso8601() -> String {
    // ISO-8601 in UTC without pulling chrono in. The calendar conversion
    // lives in `extract::build_helpers::timestamp` — this file used to
    // carry its own copy, which meant the repo held three implementations
    // (two correct, one not). One owner now.
    use crate::extract::build_helpers::iso8601_z_from_unix;
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    iso8601_z_from_unix(now)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tempdir(label: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "larql_checkpoint_{}_{}_{}",
            label,
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    fn options() -> ExtractOptions {
        ExtractOptions::new(
            ExtractLevel::Browse,
            StorageDtype::F32,
            QuantFormat::None,
            10,
            0,
            false,
            &WriteWeightsOptions::default(),
            &KquantWriteOptions::default(),
        )
    }

    /// Every option changes some output byte, so a change to any one of them
    /// must keep the finished phases of the earlier run from being reused.
    #[test]
    fn compatibility_rejects_a_change_to_any_option() {
        let cp = Checkpoint::fresh(Path::new("/src"), "m", 1, options());
        let matches = |o: &ExtractOptions| cp.is_compatible_with(Path::new("/src"), "m", 1, o);
        assert!(matches(&options()));

        let changes: [fn(&mut ExtractOptions); 11] = [
            |o| o.level = ExtractLevel::All,
            |o| o.dtype = StorageDtype::F16,
            |o| o.quant = QuantFormat::Q4K,
            |o| o.down_top_k += 1,
            |o| o.summary_features_per_expert += 1,
            |o| o.drop_gate_vectors = true,
            |o| o.ffn_compact = true,
            |o| o.skip_attn = true,
            |o| o.skip_ffn = true,
            |o| o.down_q4k = true,
            |o| o.feature_major_down = true,
        ];
        for (i, change) in changes.iter().enumerate() {
            let mut other = options();
            change(&mut other);
            assert!(!matches(&other), "option change {i} was not noticed");
        }
    }

    #[test]
    fn a_checkpoint_without_recorded_options_matches_no_run() {
        let mut cp = Checkpoint::fresh(Path::new("/src"), "m", 1, options());
        cp.options = None;
        assert!(!cp.is_compatible_with(Path::new("/src"), "m", 1, &options()));
    }

    #[test]
    fn missing_checkpoint_loads_as_none() {
        let dir = tempdir("missing");
        assert!(Checkpoint::load(&dir).unwrap().is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn round_trip_preserves_completed_phases() {
        let dir = tempdir("round");
        let mut cp = Checkpoint::fresh(Path::new("/src"), "model-x", 34, options());
        cp.mark(ExtractPhase::Gate, &dir).unwrap();
        cp.mark(ExtractPhase::DownMeta, &dir).unwrap();

        let loaded = Checkpoint::load(&dir).unwrap().expect("present");
        assert_eq!(loaded.version, 1);
        assert_eq!(loaded.model_name, "model-x");
        assert_eq!(loaded.num_layers, 34);
        assert!(loaded.is_complete(ExtractPhase::Gate));
        assert!(loaded.is_complete(ExtractPhase::DownMeta));
        assert!(!loaded.is_complete(ExtractPhase::Weights));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mark_is_idempotent() {
        let dir = tempdir("idem");
        let mut cp = Checkpoint::fresh(Path::new("/src"), "m", 1, options());
        cp.mark(ExtractPhase::Gate, &dir).unwrap();
        cp.mark(ExtractPhase::Gate, &dir).unwrap();
        assert_eq!(cp.completed.len(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn clear_removes_file() {
        let dir = tempdir("clear");
        let mut cp = Checkpoint::fresh(Path::new("/src"), "m", 1, options());
        cp.mark(ExtractPhase::Gate, &dir).unwrap();
        assert!(checkpoint_path(&dir).exists());
        Checkpoint::clear(&dir).unwrap();
        assert!(!checkpoint_path(&dir).exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn compatibility_rejects_different_model() {
        let dir = tempdir("compat");
        let cp = Checkpoint::fresh(Path::new("/src/a"), "model-a", 34, options());
        cp.save(&dir).unwrap();
        let loaded = Checkpoint::load(&dir).unwrap().unwrap();

        // Same model — compatible.
        assert!(loaded.is_compatible_with(Path::new("/src/a"), "model-a", 34, &options()));
        // Different source dir — invalidate.
        assert!(!loaded.is_compatible_with(Path::new("/src/b"), "model-a", 34, &options()));
        // Different model name — invalidate.
        assert!(!loaded.is_compatible_with(Path::new("/src/a"), "model-b", 34, &options()));
        // Different layer count — invalidate.
        assert!(!loaded.is_compatible_with(Path::new("/src/a"), "model-a", 35, &options()));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn iso8601_known_dates() {
        // Sanity-check the shared civil calendar against known Unix
        // timestamps. 1777680000 = 2026-05-02T00:00:00Z (the old comment
        // here said 2026-04-25 and disagreed with its own assertion).
        use crate::extract::build_helpers::iso8601_from_unix;
        assert_eq!(iso8601_from_unix(0), "1970-01-01T00:00:00");
        assert_eq!(iso8601_from_unix(1_777_680_000), "2026-05-02T00:00:00");
    }

    #[test]
    fn current_iso8601_agrees_with_the_clock() {
        use crate::extract::build_helpers::iso8601_z_from_unix;
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs();
        assert_eq!(current_iso8601()[..10], iso8601_z_from_unix(now)[..10]);
    }
}
