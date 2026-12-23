//! Reading one `weight_manifest.json` entry's bytes.
//!
//! Every manifest entry is a promise. A file cut short by an interrupted
//! copy used to be skipped entry by entry, and the model then loaded with
//! tensors missing: the forward pass skips a missing bias or norm without a
//! word, and a missing output head was replaced by the embeddings. Both
//! read as a working model that answers wrongly.
//!
//! The one entry that may go unread is one whose whole FILE is absent
//! because the vindex is a slice: `larql slice` copies a subset of the
//! files and leaves the manifest naming all of them. The slice records what
//! it kept in `extract_level`, so that is what decides.

use std::collections::HashMap;
use std::path::Path;

use larql_models::WeightArray;
use ndarray::Array2;

use super::super::write_f32::WeightEntry;
use super::LoadWeightsOptions;
use crate::config::dtype::{bytes_per_float, decode_floats, StorageDtype};
use crate::config::ExtractLevel;
use crate::error::VindexError;
use crate::format::filenames::PLE_WEIGHTS_BIN;

/// Manifest key of the output projection.
pub(super) const LM_HEAD_KEY: &str = "lm_head.weight";

/// The mapped files a manifest names, each opened once.
pub(super) struct EntryFiles<'a> {
    dir: &'a Path,
    level: ExtractLevel,
    /// `None`: no such file. `Some(None)`: an empty one.
    maps: HashMap<String, Option<Option<memmap2::Mmap>>>,
}

impl<'a> EntryFiles<'a> {
    pub(super) fn new(dir: &'a Path, level: ExtractLevel) -> Self {
        Self {
            dir,
            level,
            maps: HashMap::new(),
        }
    }

    /// The bytes `entry` names in `file`: `None` when this slice may lack
    /// that file, an error for anything else that is not there.
    pub(super) fn bytes(
        &mut self,
        entry: &WeightEntry,
        file: &str,
    ) -> Result<Option<&[u8]>, VindexError> {
        if !self.maps.contains_key(file) {
            let map = open(&self.dir.join(file))?;
            self.maps.insert(file.to_string(), map);
        }
        let Some(data) = self.maps[file].as_ref() else {
            if may_be_sliced_away(self.level, entry) {
                return Ok(None);
            }
            return Err(VindexError::Parse(format!(
                "{file} is missing, and a vindex at extract level {} needs it for `{}`; \
                 copy or extract the vindex again",
                self.level, entry.key
            )));
        };
        let held = data.as_ref().map_or(0, |map| map.len());
        let range = usize::try_from(entry.offset)
            .ok()
            .zip(usize::try_from(entry.length).ok())
            .and_then(|(start, len)| Some(start..start.checked_add(len)?));
        range
            .and_then(|range| data.as_ref().map_or(Some(&[][..]), |m| m.get(range)))
            .filter(|bytes| bytes.len() as u64 == entry.length)
            .map(Some)
            .ok_or_else(|| {
                VindexError::Parse(format!(
                    "{file} is {held} bytes, too short for `{}` ({} bytes at {}); it was \
                     truncated, so copy or extract the vindex again",
                    entry.key, entry.length, entry.offset
                ))
            })
    }

    /// The mapped files, for a caller that keeps reading them.
    pub(super) fn into_maps(self) -> impl Iterator<Item = (String, memmap2::Mmap)> {
        self.maps
            .into_iter()
            .filter_map(|(name, map)| Some((name, map??)))
    }
}

/// Map `path`: `None` when it does not exist, `Some(None)` when it is
/// empty (which cannot be mapped on every platform).
fn open(path: &Path) -> Result<Option<Option<memmap2::Mmap>>, VindexError> {
    let named = |e: String| VindexError::Parse(format!("open {}: {e}", path.display()));
    match std::fs::File::open(path) {
        Ok(file) => super::map_if_nonempty(&file)
            .map(Some)
            .map_err(|e| named(e.to_string())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(named(e.to_string())),
    }
}

/// Whether a vindex at `level` may lack the file holding `entry`: the
/// parts `larql slice` leaves out below that level.
pub(super) fn may_be_sliced_away(level: ExtractLevel, entry: &WeightEntry) -> bool {
    if entry.key == LM_HEAD_KEY {
        // An attention + FFN slice without the head is `inference`.
        level < ExtractLevel::All
    } else if entry.file == PLE_WEIGHTS_BIN || LoadWeightsOptions::is_attn_key(&entry.key) {
        !level.writes_attn()
    } else {
        LoadWeightsOptions::is_ffn_key(&entry.key) && !level.writes_ffn()
    }
}

/// `entry`'s floats. The width comes from the byte count, not from
/// `index.json`: a gate conversion can change the recorded dtype while the
/// weight files keep theirs. A count that fits neither width is refused.
pub(super) fn floats(entry: &WeightEntry, bytes: &[u8]) -> Result<Vec<f32>, VindexError> {
    let values = entry
        .shape
        .iter()
        .try_fold(1usize, |n, &dim| n.checked_mul(dim));
    [StorageDtype::F32, StorageDtype::F16]
        .into_iter()
        .find(|&dtype| {
            values.and_then(|n| n.checked_mul(bytes_per_float(dtype))) == Some(bytes.len())
        })
        .map(|dtype| decode_floats(bytes, dtype))
        .ok_or_else(|| {
            VindexError::Parse(format!(
                "`{}` is {} bytes, which is neither f32 nor f16 for shape {:?}",
                entry.key,
                bytes.len(),
                entry.shape
            ))
        })
}

/// The rows and columns of a two-dimensional entry.
pub(super) fn matrix_shape(entry: &WeightEntry) -> Result<(usize, usize), VindexError> {
    match entry.shape[..] {
        [rows, cols] => Ok((rows, cols)),
        _ => Err(VindexError::Parse(format!(
            "`{}` is stored as a matrix but declares shape {:?}",
            entry.key, entry.shape
        ))),
    }
}

/// `values` as the matrix `entry` declares.
pub(super) fn matrix(entry: &WeightEntry, values: Vec<f32>) -> Result<WeightArray, VindexError> {
    Array2::from_shape_vec(matrix_shape(entry)?, values)
        .map(Array2::into_shared)
        .map_err(|e| VindexError::Parse(format!("`{}`: {e}", entry.key)))
}
