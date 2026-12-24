//! Mmap-based tensor source for the streaming extraction pipeline.
//!
//! Named `tensor_io` rather than `safetensors` to avoid shadowing the
//! external `safetensors` crate inside the parent module.
//!
//! Two backing formats:
//!  - **safetensors**: HF-canonical layout, key already in HF form after
//!    `normalize_key` strips the architecture-specific prefix.
//!  - **GGUF**: llama.cpp blockwise quants (Q4_K, Q4_0, BF16, F32, …),
//!    keyed by GGUF tensor name (`blk.L.attn_q.weight`). Names, shapes and
//!    the values llama.cpp's converter rewrote are put back to what the HF
//!    checkpoint held, with the same rules as the in-memory loader.
//!
//! Types:
//!  - [`MmapShard`] keeps a safetensors file handle + mmap alive.
//!  - [`TensorSource`] dispatches `get_tensor_f32` over either backend.
//!  - [`GateSink`] is the gate-vector writer abstraction (real file or
//!    `/dev/null` when `--drop-gate-vectors` is set).
//!  - `normalize_key` strips a fixed prefix list from a safetensors key.

use std::collections::HashMap;
use std::io::{BufWriter, Write};
use std::path::Path;

use larql_models::loading::gguf::{
    normalize_gguf_key_for_arch, refuse_unloadable_tensors, restore_checkpoint_values, GgufFile,
    GgufTensorInfo,
};
use larql_models::ModelArchitecture;
use ndarray::Array2;

use crate::error::VindexError;

/// Mmap'd safetensors file — kept alive for the duration of extraction.
pub(super) struct MmapShard {
    pub(super) _file: std::fs::File,
    pub(super) mmap: memmap2::Mmap,
}

/// Tensor source for the streaming pipeline. Dispatches `get_tensor_f32`
/// between mmap'd safetensors and mmap'd GGUF blockwise-quantised tensors.
///
/// The MXFP4 raw-pair path (packed expert gate_up/down in DeepSeek-V4)
/// is safetensors-only — GGUF stacks a layer's experts into 3-D tensors,
/// which opening the source refuses.
pub(super) enum TensorSource {
    Safetensors {
        shards: Vec<MmapShard>,
        /// hf_key → (shard_idx, safetensors-internal name)
        index: HashMap<String, (usize, String)>,
    },
    Gguf(GgufTensorSource),
}

/// GGUF backend for [`TensorSource`]. Owns the parsed `GgufFile` (multi-
/// shard aware) plus one mmap per shard. Eager mmap is cheap (virtual
/// address space, not RAM) so the OS only pages in tensors we touch.
///
/// Holds the architecture, which says how each tensor was laid out and what
/// the converter did to its values. No caller sees a GGUF tensor as stored:
/// raw quantised bytes are never lent out, because a tensor whose rows or
/// values were rewritten would carry the rewrite with it.
pub(super) struct GgufTensorSource {
    gguf: GgufFile,
    shard_mmaps: Vec<memmap2::Mmap>,
    /// Architecture key (prefix-stripped) → index into `gguf.tensor_infos`.
    index: HashMap<String, usize>,
    arch: Box<dyn ModelArchitecture>,
}

impl TensorSource {
    /// Whether the source holds a tensor under this (normalised) key.
    pub(super) fn contains(&self, key: &str) -> bool {
        match self {
            TensorSource::Safetensors { index, .. } => index.contains_key(key),
            TensorSource::Gguf(g) => g.index.contains_key(key),
        }
    }

    /// Read a 2D tensor by HF-canonical key, dequantising to f32.
    ///
    /// `Ok(None)` means only that the key is absent. A tensor that is there
    /// but is not 2D, or is in a dtype this path cannot decode, is an error:
    /// answering "absent" for it dropped the tensor without a word.
    pub(super) fn get_tensor_f32(&self, key: &str) -> Result<Option<Array2<f32>>, VindexError> {
        match self {
            TensorSource::Safetensors { shards, index } => get_tensor_f32(shards, index, key),
            TensorSource::Gguf(g) => g.get_tensor_f32(key),
        }
    }

    /// [`Self::get_tensor_f32`] for a tensor the layer cannot do without.
    pub(super) fn require_tensor_f32(&self, key: &str) -> Result<Array2<f32>, VindexError> {
        self.get_tensor_f32(key)?
            .ok_or_else(|| VindexError::MissingTensor(key.to_string()))
    }

    /// Read a 1D tensor (a bias), dequantising to f32. As for
    /// [`Self::get_tensor_f32`], `Ok(None)` means only that it is absent.
    pub(super) fn get_vector_f32(&self, key: &str) -> Result<Option<Vec<f32>>, VindexError> {
        match self {
            TensorSource::Safetensors { shards, index } => {
                let Some(view) = find_view(shards, index, key)? else {
                    return Ok(None);
                };
                require_rank(key, view.shape(), VECTOR_RANK)?;
                decode_floats(key, &view).map(Some)
            }
            TensorSource::Gguf(g) => {
                let Some(&i) = g.index.get(key) else {
                    return Ok(None);
                };
                let info = &g.gguf.tensor_infos[i];
                require_rank(key, info.dims(), VECTOR_RANK)?;
                let mut values = g.read_floats(info)?;
                g.restore(key, &[values.len()], &mut values)?;
                Ok(Some(values))
            }
        }
    }

    /// Borrow one tensor's raw bytes and shape (MXFP4 blocks / scales).
    /// GGUF has no MXFP4-packed format, so nothing resolves there.
    pub(super) fn require_raw(
        &self,
        key: &str,
    ) -> Result<safetensors::tensor::TensorView<'_>, VindexError> {
        let view = match self {
            TensorSource::Safetensors { shards, index } => find_view(shards, index, key)?,
            TensorSource::Gguf(_) => None,
        };
        view.ok_or_else(|| VindexError::MissingTensor(key.to_string()))
    }

    /// Borrow the safetensors shards as `&[u8]` slices, for callers that
    /// need to hand the raw mmap to a separate writer subsystem
    /// (`StreamingWeights`). Returns `None` for the GGUF variant.
    pub(super) fn safetensors_mmap_refs(&self) -> Option<Vec<&[u8]>> {
        match self {
            TensorSource::Safetensors { shards, .. } => {
                Some(shards.iter().map(|s| s.mmap.as_ref()).collect())
            }
            TensorSource::Gguf(_) => None,
        }
    }

    /// Borrow the safetensors tensor index. Returns `None` for the GGUF
    /// variant.
    pub(super) fn safetensors_index(&self) -> Option<&HashMap<String, (usize, String)>> {
        match self {
            TensorSource::Safetensors { index, .. } => Some(index),
            TensorSource::Gguf(_) => None,
        }
    }
}

impl GgufTensorSource {
    /// Open the GGUF at `path` (and the rest of its split), refusing a file
    /// that holds a tensor this build cannot place. Reads headers only.
    pub(super) fn open(path: &Path) -> Result<Self, VindexError> {
        let gguf = GgufFile::open(path)
            .map_err(|e| VindexError::Parse(format!("open GGUF {}: {e}", path.display())))?;
        let arch = architecture_of(&gguf)?;
        refuse_unloadable_tensors(&gguf, &|_| false, &*arch)
            .map_err(|e| VindexError::Parse(e.to_string()))?;

        let mut shard_mmaps: Vec<memmap2::Mmap> = Vec::with_capacity(gguf.shards.len());
        for shard in &gguf.shards {
            let file = std::fs::File::open(&shard.path)
                .map_err(|e| VindexError::Parse(format!("open {}: {e}", shard.path.display())))?;
            // SAFETY: the mapping is read-only and the shard is an input this
            // process never writes.
            let mmap = unsafe { memmap2::Mmap::map(&file) }
                .map_err(|e| VindexError::Parse(format!("mmap {}: {e}", shard.path.display())))?;
            shard_mmaps.push(mmap);
        }

        let mut index: HashMap<String, usize> = HashMap::with_capacity(gguf.tensor_infos.len());
        for (i, info) in gguf.tensor_infos.iter().enumerate() {
            let key = normalize_gguf_key_for_arch(info.name(), gguf.architecture());
            // First-write wins: if the same key normalises twice (it
            // shouldn't, but defensively), keep the earlier one rather
            // than silently flipping shard_idx on the caller.
            index
                .entry(normalize_key(&key, arch.key_prefixes_to_strip()))
                .or_insert(i);
        }

        Ok(Self {
            gguf,
            shard_mmaps,
            index,
            arch,
        })
    }

    /// The architecture this file's metadata declares.
    pub(super) fn detect_architecture(&self) -> Result<Box<dyn ModelArchitecture>, VindexError> {
        architecture_of(&self.gguf)
    }

    /// How many tensors the file holds, and across how many shards.
    pub(super) fn counts(&self) -> (usize, usize) {
        (self.gguf.tensor_infos.len(), self.gguf.shards.len())
    }

    /// Undo what the converter did to the values of `key`, which must be
    /// dequantised and in the HF layout.
    fn restore(&self, key: &str, shape: &[usize], values: &mut [f32]) -> Result<(), VindexError> {
        restore_checkpoint_values(key, shape, values, self.gguf.architecture(), &*self.arch)
            .map_err(|e| VindexError::Parse(e.to_string()))
    }

    /// The `(rows, columns)` the HF checkpoint stores `key` in, for the
    /// tensors some converters write transposed. The same set, from the same
    /// architecture facts, as the in-memory loader re-orients.
    fn expected_shape(&self, key: &str) -> Option<(usize, usize)> {
        let arch = &*self.arch;
        let config = arch.config();
        let hidden = config.hidden_size;
        let is = |name: &str| normalize_key(name, arch.key_prefixes_to_strip()) == key;
        if is(arch.embed_key()) {
            return Some((config.vocab_size?, hidden));
        }
        let layer = key.split('.').find_map(|part| part.parse::<usize>().ok())?;
        let ffn = config.intermediate_size;
        let head_dim = arch.head_dim_for_layer(layer);
        let query = arch.num_q_heads_for_layer(layer) * head_dim;
        let key_value = arch.num_kv_heads_for_layer(layer) * head_dim;
        [
            (arch.ffn_gate_key(layer), (ffn, hidden)),
            (arch.ffn_up_key(layer), (ffn, hidden)),
            (arch.ffn_down_key(layer), (hidden, ffn)),
            (arch.attn_q_key(layer), (query, hidden)),
            (arch.attn_k_key(layer), (key_value, hidden)),
            (arch.attn_v_key(layer), (key_value, hidden)),
            (arch.attn_o_key(layer), (hidden, query)),
        ]
        .into_iter()
        .find_map(|(name, shape)| is(&name).then_some(shape))
    }

    fn get_tensor_f32(&self, key: &str) -> Result<Option<Array2<f32>>, VindexError> {
        let Some(&i) = self.index.get(key) else {
            return Ok(None);
        };
        let info = &self.gguf.tensor_infos[i];
        require_rank(key, info.dims(), MATRIX_RANK)?;
        let floats = self.read_floats(info)?;

        // GGUF dim ordering: dims[0] = columns (innermost/fastest),
        // dims[1] = rows (outermost). Raw bytes are contiguous along
        // dims[0], so reshaping to (rows, cols) = (dims[1], dims[0])
        // gives ndarray's row-major layout matching the HF convention.
        let (columns, rows) = (info.dims()[0] as usize, info.dims()[1] as usize);
        let stored = Array2::from_shape_vec((rows, columns), floats)
            .map_err(|e| VindexError::Parse(format!("gguf tensor {}: {e}", info.name())))?;

        // Transposed only on an exact match; any other shape is the caller's
        // to judge.
        let mut tensor = match self.expected_shape(key) {
            Some(expected) if expected != (rows, columns) && expected == (columns, rows) => {
                stored.t().as_standard_layout().into_owned()
            }
            _ => stored,
        };
        let shape = [tensor.nrows(), tensor.ncols()];
        let values = tensor
            .as_slice_mut()
            .expect("both arms above build a standard-layout array");
        self.restore(key, &shape, values)?;
        Ok(Some(tensor))
    }

    /// Dequantise one tensor's elements, in storage order.
    fn read_floats(&self, info: &GgufTensorInfo) -> Result<Vec<f32>, VindexError> {
        let shard_idx = info.shard_idx();
        let mmap = &self.shard_mmaps[shard_idx];
        let data_offset = self.gguf.shards[shard_idx].data_offset;
        let abs_offset = data_offset.checked_add(info.offset()).ok_or_else(|| {
            VindexError::Parse(format!(
                "gguf tensor {}: data_offset {data_offset} + offset {} overflows",
                info.name(),
                info.offset(),
            ))
        })?;

        let n_elements = info
            .dims()
            .iter()
            .try_fold(1u64, |count, &dim| count.checked_mul(dim))
            .and_then(|count| usize::try_from(count).ok())
            .ok_or_else(|| {
                VindexError::Parse(format!(
                    "gguf tensor {}: element count of dims {:?} overflows",
                    info.name(),
                    info.dims(),
                ))
            })?;

        let data_size = larql_models::quant::ggml::tensor_data_size(info.tensor_type(), n_elements)
            .map_err(|e| VindexError::Parse(e.to_string()))?;
        let abs_offset_usize = usize::try_from(abs_offset).map_err(|_| {
            VindexError::Parse(format!(
                "gguf tensor {}: abs_offset {abs_offset} exceeds usize",
                info.name(),
            ))
        })?;
        let end = abs_offset_usize.checked_add(data_size).ok_or_else(|| {
            VindexError::Parse(format!(
                "gguf tensor {}: offset+size overflows",
                info.name(),
            ))
        })?;
        if end > mmap.len() {
            return Err(VindexError::Parse(format!(
                "gguf tensor {} out of bounds: end {end} > shard len {}",
                info.name(),
                mmap.len(),
            )));
        }

        let raw = &mmap[abs_offset_usize..end];
        larql_models::quant::ggml::dequantize(raw, info.tensor_type(), n_elements)
            .map_err(|e| VindexError::Parse(e.to_string()))
    }
}

/// The architecture a GGUF's metadata declares, refusing what the config
/// cannot carry.
fn architecture_of(gguf: &GgufFile) -> Result<Box<dyn ModelArchitecture>, VindexError> {
    gguf.checked_config_json()
        .and_then(|config| larql_models::detect_from_json_validated(&config))
        .map_err(|e| VindexError::Parse(e.to_string()))
}

/// Sink for gate-vector bytes. With `--drop-gate-vectors` the writer
/// still walks every layer (so `layer_infos` is populated for
/// `index.json`) but redirects bytes to `/dev/null` — they're
/// recoverable from `interleaved_kquant.bin` at load time.
pub(super) enum GateSink {
    File(BufWriter<std::fs::File>),
    Discard(std::io::Sink),
}

impl Write for GateSink {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            GateSink::File(f) => f.write(buf),
            GateSink::Discard(s) => s.write(buf),
        }
    }
    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            GateSink::File(f) => f.flush(),
            GateSink::Discard(s) => s.flush(),
        }
    }
}

/// Rank of a weight matrix.
const MATRIX_RANK: usize = 2;
/// Rank of a bias.
const VECTOR_RANK: usize = 1;

fn require_rank<D: std::fmt::Debug>(
    key: &str,
    shape: &[D],
    expected: usize,
) -> Result<(), VindexError> {
    if shape.len() == expected {
        return Ok(());
    }
    Err(VindexError::Parse(format!(
        "tensor {key} has shape {shape:?}; this extraction reads it as a rank-{expected} \
         tensor and would otherwise drop it"
    )))
}

/// Locate a tensor by its normalised key. `Ok(None)` when it is absent.
fn find_view<'a>(
    shards: &'a [MmapShard],
    index: &HashMap<String, (usize, String)>,
    key: &str,
) -> Result<Option<safetensors::tensor::TensorView<'a>>, VindexError> {
    let Some((shard_idx, tensor_name)) = index.get(key) else {
        return Ok(None);
    };
    safetensors::SafeTensors::deserialize(&shards[*shard_idx].mmap)
        .and_then(|st| st.tensor(tensor_name))
        .map(Some)
        .map_err(|e| VindexError::Parse(format!("tensor {key}: {e}")))
}

/// Decode a plain float tensor. Any other dtype is refused by name.
fn decode_floats(
    key: &str,
    view: &safetensors::tensor::TensorView<'_>,
) -> Result<Vec<f32>, VindexError> {
    match view.dtype() {
        safetensors::Dtype::F32 => Ok(view
            .data()
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect()),
        safetensors::Dtype::F16 => Ok(crate::format::quant::half::decode_f16(view.data())),
        safetensors::Dtype::BF16 => Ok(crate::format::quant::half::decode_bf16(view.data())),
        other => Err(VindexError::UnsupportedDtype(format!(
            "{other:?} for tensor {key}; extraction decodes F32, F16, BF16 and I8 weights \
             paired with an F8_E8M0 scale"
        ))),
    }
}

/// Get a 2D tensor from mmap'd safetensors, dequantizing to f32.
pub(super) fn get_tensor_f32(
    shards: &[MmapShard],
    index: &HashMap<String, (usize, String)>,
    key: &str,
) -> Result<Option<Array2<f32>>, VindexError> {
    let (shard_idx, tensor_name) = match index.get(key) {
        Some(v) => v,
        None => return Ok(None),
    };

    let st = safetensors::SafeTensors::deserialize(&shards[*shard_idx].mmap)
        .map_err(|e| VindexError::Parse(e.to_string()))?;

    let view = st
        .tensor(tensor_name)
        .map_err(|e| VindexError::Parse(e.to_string()))?;

    let shape = view.shape();
    require_rank(key, shape, MATRIX_RANK)?;

    // MXFP4 (DeepSeek-V4 expert weights): the streaming extract has its own
    // f32 decoder separate from `larql-models::loading::safetensors`, so the
    // I8+F8_E8M0 pairing has to be detected here too. Without it,
    // `gate_vectors.bin` came out 0 bytes for V4 models because every layer's
    // gate fell into the unsupported-dtype arm below.
    //
    // Detection contract: `.weight` tensor with `I8` dtype and a `.scale`
    // companion of dtype `F8_E8M0` whose row count matches and whose column
    // count divides the unpacked-cols evenly into a sane group size
    // {16, 32, 64, 128}. Anything else falls through to the dtype match.
    if view.dtype() == safetensors::Dtype::I8 && tensor_name.ends_with(".weight") {
        let scale_name = tensor_name.replacen(".weight", ".scale", 1);
        if let Ok(scale_view) = st.tensor(&scale_name) {
            if scale_view.dtype() == safetensors::Dtype::F8_E8M0 {
                let s_shape = scale_view.shape();
                if s_shape.len() == 2 && s_shape[0] == shape[0] {
                    let cols_unpacked = shape[1] * 2;
                    if s_shape[1] > 0 && cols_unpacked % s_shape[1] == 0 {
                        let group_size = cols_unpacked / s_shape[1];
                        if [16usize, 32, 64, 128].contains(&group_size) {
                            let unpacked = larql_models::quant::mxfp4::dequantize_expert(
                                view.data(),
                                scale_view.data(),
                                shape[0],
                                s_shape[1],
                            )
                            .map_err(|e| VindexError::Parse(e.to_string()))?;
                            let arr = Array2::from_shape_vec((shape[0], cols_unpacked), unpacked)
                                .map_err(|e| VindexError::Parse(e.to_string()))?;
                            return Ok(Some(arr));
                        }
                    }
                }
            }
        }
    }

    let data = decode_floats(key, &view)?;
    let arr = Array2::from_shape_vec((shape[0], shape[1]), data)
        .map_err(|e| VindexError::Parse(e.to_string()))?;
    Ok(Some(arr))
}

pub(super) fn normalize_key(key: &str, prefixes: &[&str]) -> String {
    for prefix in prefixes {
        if let Some(stripped) = key.strip_prefix(prefix) {
            return stripped.to_string();
        }
    }
    key.to_string()
}

#[cfg(test)]
mod tests;
