//! The safetensors shards of one checkpoint, opened together.
//!
//! A checkpoint is split by size, not by meaning: a quantised weight and its
//! scale can land in different files. Lookups therefore go through every
//! shard rather than the one being read.

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use safetensors::tensor::TensorView;
use safetensors::SafeTensors;

use crate::detect::ModelError;
use crate::inventory::tensors::indexed_shards;

use super::{SAFETENSORS_EXT, WEIGHTS_DIR};

/// One mapped shard file.
pub(super) struct Shard {
    pub path: PathBuf,
    pub mmap: memmap2::Mmap,
}

/// The checkpoint's safetensors files in name order. MLX exports keep them in
/// a `weights/` subdirectory.
pub(super) fn discover_shards(model_dir: &Path) -> Result<Vec<PathBuf>, ModelError> {
    let mut files = Vec::new();
    for dir in [model_dir.to_path_buf(), model_dir.join(WEIGHTS_DIR)] {
        if files.is_empty() && dir.is_dir() {
            files = safetensors_in(&dir)?;
            if !files.is_empty() {
                refuse_missing_shards(&dir)?;
            }
        }
    }
    files.sort();
    if files.is_empty() {
        return Err(ModelError::NoSafetensors(model_dir.to_path_buf()));
    }
    Ok(files)
}

pub(super) fn safetensors_in(dir: &Path) -> Result<Vec<PathBuf>, ModelError> {
    Ok(std::fs::read_dir(dir)?
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|ext| ext == SAFETENSORS_EXT))
        .collect())
}

/// Refuse a directory whose index names shards it does not hold, as an
/// interrupted download leaves behind.
pub(super) fn refuse_missing_shards(dir: &Path) -> Result<(), ModelError> {
    let missing: Vec<String> = indexed_shards(dir)?
        .unwrap_or_default()
        .into_iter()
        .filter(|file| !dir.join(file).exists())
        .collect();
    if missing.is_empty() {
        return Ok(());
    }
    Err(ModelError::Parse(format!(
        "{} is incomplete: its safetensors index names {} shard(s) that are not there ({}). \
         Finish the download first",
        dir.display(),
        missing.len(),
        missing.join(", ")
    )))
}

pub(super) fn open_shards(paths: Vec<PathBuf>) -> Result<Vec<Shard>, ModelError> {
    paths
        .into_iter()
        .map(|path| {
            let file = std::fs::File::open(&path)?;
            // SAFETY: the mapping is read-only, and like every mmap-first load
            // here it relies on the checkpoint not being modified while open.
            let mmap = unsafe { memmap2::Mmap::map(&file)? };
            Ok(Shard { path, mmap })
        })
        .collect()
}

/// Every tensor of the checkpoint, by its on-disk name.
pub(super) struct ShardViews<'a> {
    shards: Vec<SafeTensors<'a>>,
    shard_of: HashMap<String, usize>,
}

impl<'a> ShardViews<'a> {
    pub(super) fn new(buffers: impl IntoIterator<Item = &'a [u8]>) -> Result<Self, ModelError> {
        let shards = buffers
            .into_iter()
            .map(|bytes| {
                SafeTensors::deserialize(bytes).map_err(|e| ModelError::Parse(e.to_string()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let shard_of = shards
            .iter()
            .enumerate()
            .flat_map(|(i, st)| st.names().into_iter().map(move |n| (n.to_string(), i)))
            .collect();
        Ok(Self { shards, shard_of })
    }

    /// Every tensor name, in a stable order.
    pub(super) fn names(&self) -> BTreeSet<&str> {
        self.shard_of.keys().map(String::as_str).collect()
    }

    pub(super) fn get(&self, name: &str) -> Option<TensorView<'a>> {
        self.shards[*self.shard_of.get(name)?].tensor(name).ok()
    }

    /// The tensors of shard `index`, in the order the shards were given.
    pub(super) fn shard(&self, index: usize) -> &SafeTensors<'a> {
        &self.shards[index]
    }
}
