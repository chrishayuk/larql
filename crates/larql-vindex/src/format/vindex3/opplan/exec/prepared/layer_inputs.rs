//! The per-token input stream and each layer's read of it, as executed.

use larql_models::config::{Activation, LayerInputStream};

use super::super::super::{LayerInputOp, LayerInputStreamOp, OperandRef};
use super::super::backend::PlanBackend;
use super::super::kernels::activate;
use super::super::operands::{widen, OperandSource};
use super::width_projection::WidthProjection;
use super::PreparedNorm;
use crate::error::VindexError;
use crate::format::vindex3::represent::physical::WeightRegion;

/// The per-token table: mapped, never loaded. It is the largest tensor of the
/// models that have one, and a position reads one row of it.
struct LookupTable {
    name: String,
    dtype: String,
    region: WeightRegion,
    rows: usize,
    row_bytes: usize,
}

impl LookupTable {
    fn map(operand: &OperandRef, store: OperandSource<'_>) -> Result<Self, VindexError> {
        let refuse = |why: &str| {
            VindexError::Parse(format!(
                "the per-layer input table `{}/{}` {why}",
                operand.object, operand.tensor
            ))
        };
        if store.is_overridden(operand) || store.is_patched(operand) {
            return Err(refuse(
                "carries an edit, and its rows are read from the container",
            ));
        }
        let (&[rows, cols], Some(len), Some(dtype)) = (
            operand.shape.as_slice(),
            store.stored_len(operand),
            store.stored_dtype(operand),
        ) else {
            return Err(refuse("is not a stored matrix"));
        };
        let bytes = usize::try_from(len).map_err(|_| refuse("is larger than this machine maps"))?;
        if rows == 0 || bytes % rows != 0 {
            return Err(refuse("does not divide into its declared rows"));
        }
        let table = Self {
            name: operand.tensor.clone(),
            dtype: dtype.to_string(),
            region: store.store().map_region(operand, len)?,
            rows,
            row_bytes: bytes / rows,
        };
        if table.row(0)?.len() != cols {
            return Err(refuse("stores rows of another width than it declares"));
        }
        Ok(table)
    }

    fn row(&self, token: u32) -> Result<Vec<f32>, VindexError> {
        let token = token as usize;
        if token >= self.rows {
            return Err(VindexError::Parse(format!(
                "token id {token} is outside the per-layer input table's {} rows",
                self.rows
            )));
        }
        let start = token * self.row_bytes;
        widen(
            &self.dtype,
            &self.region.bytes()[start..start + self.row_bytes],
            &self.name,
        )
    }
}

/// Builds every layer's slice for one token.
pub(in super::super) struct PreparedInputStream {
    stream: LayerInputStream,
    table: LookupTable,
    projection: WidthProjection,
    norm: PreparedNorm,
}

impl PreparedInputStream {
    pub(super) fn load(
        op: &LayerInputStreamOp,
        store: OperandSource<'_>,
    ) -> Result<Self, VindexError> {
        Ok(Self {
            stream: op.stream,
            table: LookupTable::map(&op.table, store)?,
            projection: WidthProjection::of(&op.projection, store)?,
            norm: PreparedNorm::load(&op.norm, store)?,
        })
    }

    /// Every layer's slice in layer order, for `token` whose embedding enters
    /// layer 0 as `embedding`.
    fn slices<B: PlanBackend + ?Sized>(
        &self,
        backend: &B,
        token: u32,
        embedding: &[f32],
    ) -> Result<Vec<f32>, VindexError> {
        let looked_up = self.table.row(token)?;
        let mut slices = self.projection.apply(backend, embedding)?;
        let LayerInputStream {
            width,
            lookup_scale,
            projection_scale,
            combine_scale,
            ..
        } = self.stream;
        let [lookup_scale, projection_scale, combine_scale] =
            [lookup_scale, projection_scale, combine_scale].map(|scale| scale as f32);
        for (slice, row) in slices
            .chunks_exact_mut(width)
            .zip(looked_up.chunks_exact(width))
        {
            slice.iter_mut().for_each(|v| *v *= projection_scale);
            let normed = self.norm.apply(backend, slice);
            for ((out, normed), looked_up) in slice.iter_mut().zip(normed).zip(row) {
                *out = combine_scale * (lookup_scale * looked_up + normed);
            }
        }
        Ok(slices)
    }

    /// The table's mapped bytes, for the residency views.
    pub(super) fn region(&self) -> &WeightRegion {
        &self.table.region
    }

    pub(super) fn glue_bytes(&self) -> usize {
        self.projection.bytes() + std::mem::size_of_val(&self.norm.weight[..])
    }
}

/// One layer's read of its slice.
pub(in super::super) struct PreparedLayerInput {
    gate: WidthProjection,
    projection: WidthProjection,
    norm: PreparedNorm,
    activation: Activation,
}

impl PreparedLayerInput {
    pub(super) fn load(op: &LayerInputOp, store: OperandSource<'_>) -> Result<Self, VindexError> {
        Ok(Self {
            gate: WidthProjection::of(&op.gate, store)?,
            projection: WidthProjection::of(&op.projection, store)?,
            norm: PreparedNorm::load(&op.norm, store)?,
            activation: op.activation,
        })
    }

    pub(super) fn glue_bytes(&self) -> usize {
        self.gate.bytes() + self.projection.bytes() + std::mem::size_of_val(&self.norm.weight[..])
    }
}

/// One layer's read at one position.
#[derive(Clone, Copy)]
pub(in super::super) struct LayerInputSite<'a> {
    op: &'a PreparedLayerInput,
    slice: &'a [f32],
}

impl LayerInputSite<'_> {
    /// What the layer adds to the residual `h`.
    pub(in super::super) fn delta<B: PlanBackend + ?Sized>(
        &self,
        backend: &B,
        h: &[f32],
    ) -> Result<Vec<f32>, VindexError> {
        let mut gated = self.op.gate.apply(backend, h)?;
        for (gate, input) in gated.iter_mut().zip(self.slice) {
            *gate = activate(self.op.activation, *gate) * input;
        }
        let written = self.op.projection.apply(backend, &gated)?;
        Ok(self.op.norm.apply(backend, &written))
    }
}

impl super::PreparedLayer {
    /// This layer's read of `slices`, a position's whole row of them. A layer
    /// that reads the stream is never run without it.
    pub(in super::super) fn layer_input_site<'a>(
        &'a self,
        layer: usize,
        slices: Option<&'a [f32]>,
    ) -> Result<Option<LayerInputSite<'a>>, VindexError> {
        let Some(op) = &self.layer_input else {
            return Ok(None);
        };
        let width = op.gate.out_dim();
        let slice = slices.and_then(|s| s.get(layer * width..(layer + 1) * width));
        match slice {
            Some(slice) => Ok(Some(LayerInputSite { op, slice })),
            None => Err(VindexError::Parse(format!(
                "layer {layer} reads a per-token input stream and was given none"
            ))),
        }
    }
}

impl super::PreparedLayer {
    /// The read of each of the last `rows` positions of a batch, or `None` on
    /// a layer without one.
    pub(in super::super) fn layer_input_sites<'a>(
        &'a self,
        layer: usize,
        slices: Option<&'a [Vec<f32>]>,
        rows: usize,
    ) -> Result<Option<Vec<LayerInputSite<'a>>>, VindexError> {
        let slices = slices.unwrap_or_default();
        let skipped = slices.len().saturating_sub(rows);
        (0..rows)
            .map(|row| self.layer_input_site(layer, slices.get(skipped + row).map(Vec::as_slice)))
            .collect()
    }
}

impl super::PreparedOperands {
    /// Every layer's slice for `token`, or `None` on a plan without a stream.
    pub(in super::super) fn layer_inputs<B: PlanBackend + ?Sized>(
        &self,
        backend: &B,
        token: u32,
        embedding: &[f32],
    ) -> Result<Option<Vec<f32>>, VindexError> {
        self.layer_inputs
            .as_ref()
            .map(|stream| stream.slices(backend, token, embedding))
            .transpose()
    }

    /// Refuse a position that has no text token id, on a plan whose layers
    /// read a stream looked up by one.
    pub(in super::super) fn refuse_tokenless(&self) -> Result<(), VindexError> {
        if self.layer_inputs.is_none() {
            return Ok(());
        }
        Err(VindexError::Parse(
            "this plan's layers read a per-token input stream, looked up by text token id; a \
             position given as a hidden state or an external embedding has none"
                .to_string(),
        ))
    }
}
