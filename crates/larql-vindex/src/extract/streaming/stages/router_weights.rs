//! Stage 1b — router weights (MoE models only).

use std::io::{BufWriter, Write};

use crate::config::dtype::write_floats;
use crate::error::VindexError;
use crate::extract::stage_labels::*;
use crate::extract::streaming::context::StreamingContext;
use crate::extract::streaming::tensor_io::normalize_key;
use crate::format::filenames::*;

impl<'a> StreamingContext<'a> {
    /// Stage 1b — router weights (MoE models only).
    pub(in crate::extract::streaming) fn write_router_weights(
        &mut self,
    ) -> Result<(), VindexError> {
        if !self.is_moe {
            return Ok(());
        }
        self.callbacks.on_stage(STAGE_ROUTER_WEIGHTS);
        let router_path = self.output_dir.join(ROUTER_WEIGHTS_BIN);
        let mut router_file = BufWriter::new(crate::fresh_file::create(&router_path)?);
        let prefixes: Vec<&str> = self.prefixes.iter().map(|s| s.as_str()).collect();

        for layer in 0..self.num_layers {
            let router_key = self
                .arch
                .moe_router_key(layer)
                .map(|k| normalize_key(&k, &prefixes))
                .unwrap_or_default();

            let Some(tensor) = self.tensor_source.get_tensor_f32(&router_key)? else {
                continue;
            };
            let weights: Vec<f32> = tensor.iter().copied().collect();
            write_floats(&mut router_file, &weights, self.dtype)?;

            // `RouterIndex` reads a weight and a bias per layer at fixed
            // offsets, so a router without a bias stores the bias it has: zero.
            let bias_key = router_key.replace(".weight", ".bias");
            let bias = self
                .tensor_source
                .get_vector_f32(&bias_key)?
                .unwrap_or_else(|| vec![0.0; tensor.nrows()]);
            write_floats(&mut router_file, &bias, self.dtype)?;
        }
        router_file.flush()?;
        self.callbacks.on_stage_done(STAGE_ROUTER_WEIGHTS, 0.0);
        Ok(())
    }
}
