//! Writing model weights to the f32 vindex layout.

use super::super::capabilities::{ensure_standard_attention_supported, SURFACE_F32_WEIGHT_WRITER};
use super::super::mla_absorb::{self, MlaGeometry};
use crate::config::dtype::write_floats;
use crate::config::{VindexConfig, VindexModelConfig};
use crate::error::VindexError;
use crate::extract::callbacks::IndexBuildCallbacks;
use crate::format::load::load_vindex_config;
use std::io::{BufWriter, Write};
use std::path::Path;

#[allow(unused_imports)]
use super::*;

/// Explicit-options variant of [`write_model_weights`].
pub fn write_model_weights_with_opts(
    source: &dyn WeightSource,
    dir: &Path,
    callbacks: &mut dyn IndexBuildCallbacks,
    opts: WriteWeightsOptions,
) -> Result<(), VindexError> {
    callbacks.on_stage(STAGE_MODEL_WEIGHTS);
    let start = std::time::Instant::now();

    let dtype = load_vindex_config(dir)
        .map(|c| c.dtype)
        .unwrap_or(crate::config::dtype::StorageDtype::F32);

    let arch = source.arch();
    // MLA absorption: if the architecture uses MLA and all geometry dims are
    // present, we absorb Q/K/V in-flight and write standard dense tensors.
    // Otherwise fall through to the standard guard (which rejects MLA).
    let mla_geom: Option<MlaGeometry> = if arch.uses_mla() {
        match (
            arch.mla_qk_nope_head_dim(),
            arch.mla_qk_rope_head_dim(),
            arch.mla_v_head_dim(),
        ) {
            (Some(qk_nope), Some(qk_rope), Some(v_hd)) => Some(MlaGeometry {
                num_q: arch.config().num_q_heads,
                num_kv: arch.config().num_kv_heads,
                qk_nope,
                qk_rope,
                v_hd,
                kv_lora: arch.kv_lora_rank(),
                q_lora: arch.q_lora_rank(),
            }),
            _ => None,
        }
    } else {
        None
    };
    if mla_geom.is_none() {
        ensure_standard_attention_supported(arch, SURFACE_F32_WEIGHT_WRITER)?;
    }
    let num_layers = source.num_layers();
    let mut entries: Vec<WeightEntry> = Vec::new();

    // ── Attention weights ── (skipped when level < Attention)
    let write_attn = opts.level.writes_attn() && !opts.skip_attn;
    let write_ffn = opts.level.writes_ffn() && !opts.ffn_compact && !opts.skip_ffn;
    let write_lm_head = opts.level.writes_lm_head();
    // Norms are written whenever the level includes attention, even
    // if the attention *projections* are skipped (`skip_attn`): the
    // BitNet dense-only build skips the I2_S-backed projections but
    // still needs every RMSNorm (input/post-attention/sub-norms),
    // since the forward pass normalises activations with them.
    let write_norms = opts.level.writes_attn();

    if write_attn {
        let attn_path = dir.join(ATTN_WEIGHTS_BIN);
        let mut attn_file = BufWriter::new(crate::fresh_file::create(&attn_path)?);
        let mut attn_offset: u64 = 0;

        for layer in 0..num_layers {
            callbacks.on_layer_start(COMP_ATTN_WEIGHTS, layer, num_layers);

            if let Some(ref g) = mla_geom {
                // MLA absorption path: fetch the four low-rank projections,
                // absorb into dense Q/K/V, write under the standard key names
                // so the loader needs no MLA awareness.
                let hidden = arch.config().hidden_size;
                let qk_hd = g.qk_nope + g.qk_rope;
                let kv_a_key = arch.mla_kv_a_key(layer).unwrap_or_default();
                let kv_b_key = arch.mla_kv_b_key(layer).unwrap_or_default();
                let q_a_key = arch.mla_q_a_key(layer).unwrap_or_default();
                let q_b_key = arch.mla_q_b_key(layer).unwrap_or_default();

                let kv_a_raw = source.get_tensor(&kv_a_key);
                let kv_b_raw = source.get_tensor(&kv_b_key);
                let q_a_raw = source.get_tensor(&q_a_key);
                let q_b_raw = source.get_tensor(&q_b_key);

                if let (
                    Some((kv_a_d, _, _)),
                    Some((kv_b_d, _, _)),
                    Some((q_a_d, _, _)),
                    Some((q_b_d, _, _)),
                ) = (kv_a_raw, kv_b_raw, q_a_raw, q_b_raw)
                {
                    use ndarray::Array2;
                    let kv_a = Array2::from_shape_vec((g.kv_lora + g.qk_rope, hidden), kv_a_d)
                        .expect("kv_a shape mismatch");
                    let kv_b = Array2::from_shape_vec(
                        (g.num_kv * (g.qk_nope + g.v_hd), g.kv_lora),
                        kv_b_d,
                    )
                    .expect("kv_b shape mismatch");
                    let q_a = Array2::from_shape_vec((g.q_lora, hidden), q_a_d)
                        .expect("q_a shape mismatch");
                    let q_b = Array2::from_shape_vec((g.num_q * qk_hd, g.q_lora), q_b_d)
                        .expect("q_b shape mismatch");

                    let (w_q, w_k, w_v) = mla_absorb::absorb(&kv_a, &kv_b, &q_a, &q_b, g);

                    for (tensor, key, rows, cols) in [
                        (
                            w_q.into_raw_vec_and_offset().0,
                            arch.attn_q_key(layer),
                            g.num_q * qk_hd,
                            hidden,
                        ),
                        (
                            w_k.into_raw_vec_and_offset().0,
                            arch.attn_k_key(layer),
                            g.num_kv * qk_hd,
                            hidden,
                        ),
                        (
                            w_v.into_raw_vec_and_offset().0,
                            arch.attn_v_key(layer),
                            g.num_kv * g.v_hd,
                            hidden,
                        ),
                    ] {
                        let len = write_floats(&mut attn_file, &tensor, dtype)?;
                        entries.push(WeightEntry {
                            key,
                            kind: kind::TENSOR.into(),
                            shape: vec![rows, cols],
                            offset: attn_offset,
                            length: len,
                            file: ATTN_WEIGHTS_BIN.into(),
                        });
                        attn_offset += len;
                    }
                }

                // O projection is a standard linear — no absorption needed
                let o_key = arch.attn_o_key(layer);
                if let Some((data, rows, cols)) = source.get_tensor(&o_key) {
                    let len = write_floats(&mut attn_file, &data, dtype)?;
                    entries.push(WeightEntry {
                        key: o_key,
                        kind: kind::TENSOR.into(),
                        shape: vec![rows, cols],
                        offset: attn_offset,
                        length: len,
                        file: ATTN_WEIGHTS_BIN.into(),
                    });
                    attn_offset += len;
                }
            } else {
                // Standard Q/K/V/O path
                for key in &[
                    arch.attn_q_key(layer),
                    arch.attn_k_key(layer),
                    arch.attn_v_key(layer),
                    arch.attn_o_key(layer),
                ] {
                    if let Some((data, rows, cols)) = source.get_tensor(key) {
                        let len = write_floats(&mut attn_file, &data, dtype)?;
                        entries.push(WeightEntry {
                            key: key.clone(),
                            kind: kind::TENSOR.into(),
                            shape: vec![rows, cols],
                            offset: attn_offset,
                            length: len,
                            file: ATTN_WEIGHTS_BIN.into(),
                        });
                        attn_offset += len;
                    }
                }
            }

            // 1-D attention vectors stored alongside the projections:
            // QK norms, projection biases, and attention sinks. Each is
            // optional per architecture — a `None` key means the model
            // does not have that tensor, not that it may be skipped.
            //
            // Biases and sinks were added 2026-07-29: nothing had ever
            // asked for `attn_*_bias_key` here, so even architectures
            // that declared biases (qwen, gpt2, starcoder2) had them
            // dropped at extraction while the attention kernels went on
            // requesting them. See `docs/k3-funnel.md` §4.6.1.
            for key in [
                arch.attn_q_norm_key(layer),
                arch.attn_k_norm_key(layer),
                arch.attn_q_bias_key(layer),
                arch.attn_k_bias_key(layer),
                arch.attn_v_bias_key(layer),
                arch.attn_o_bias_key(layer),
                arch.attn_sinks_key(layer),
            ]
            .iter()
            .flatten()
            {
                if let Some(data) = source.get_vector(key) {
                    let bytes = crate::config::dtype::encode_floats(&data, dtype);
                    attn_file.write_all(&bytes)?;
                    entries.push(WeightEntry {
                        key: key.clone(),
                        kind: kind::VECTOR.into(),
                        shape: vec![data.len()],
                        offset: attn_offset,
                        length: bytes.len() as u64,
                        file: ATTN_WEIGHTS_BIN.into(),
                    });
                    attn_offset += bytes.len() as u64;
                }
            }

            callbacks.on_layer_done(COMP_ATTN_WEIGHTS, layer, 0.0);
        }
        attn_file.flush()?;
    } // end if write_attn

    // ── FFN up + down weights (gate is in gate_vectors.bin) ──
    //
    // Skipped entirely when `opts.level < Inference` OR
    // `opts.ffn_compact && !is_moe` (see `ffn_compact` doc for the
    // compact-mode caveats).
    //
    // MoE compact mode is not yet supported: the MoE branch below packs
    // the per-expert up/down weights *and* the router matrix into
    // `up_weights.bin`, and the loader would need expert-aware feature
    // files that don't exist yet. Refuse instead of silently corrupting.
    if opts.ffn_compact && arch.is_moe() && opts.level.writes_ffn() {
        return Err(VindexError::Parse(
            "ffn_compact not yet supported for MoE architectures — \
             per-expert feature-major files don't exist yet"
                .into(),
        ));
    }

    if write_ffn {
        let up_path = dir.join(UP_WEIGHTS_BIN);
        let mut up_file = BufWriter::new(crate::fresh_file::create(&up_path)?);
        let mut up_offset: u64 = 0;

        let down_path = dir.join(DOWN_WEIGHTS_BIN);
        let mut down_file = BufWriter::new(crate::fresh_file::create(&down_path)?);
        let mut down_offset: u64 = 0;

        for layer in 0..num_layers {
            callbacks.on_layer_start(COMP_UP_DOWN_WEIGHTS, layer, num_layers);

            if arch.is_moe() {
                for expert in 0..arch.num_experts() {
                    if let Some(key) = arch.expert_ffn_up_key(layer, expert) {
                        if let Some((data, rows, cols)) = source.get_tensor(&key) {
                            let len = write_floats(&mut up_file, &data, dtype)?;
                            entries.push(WeightEntry {
                                key,
                                kind: kind::TENSOR.into(),
                                shape: vec![rows, cols],
                                offset: up_offset,
                                length: len,
                                file: UP_WEIGHTS_BIN.into(),
                            });
                            up_offset += len;
                        }
                    }
                    if let Some(key) = arch.expert_ffn_down_key(layer, expert) {
                        if let Some((data, rows, cols)) = source.get_tensor(&key) {
                            let len = write_floats(&mut down_file, &data, dtype)?;
                            entries.push(WeightEntry {
                                key,
                                kind: kind::TENSOR.into(),
                                shape: vec![rows, cols],
                                offset: down_offset,
                                length: len,
                                file: DOWN_WEIGHTS_BIN.into(),
                            });
                            down_offset += len;
                        }
                    }
                }
                if let Some(key) = arch.moe_router_key(layer) {
                    if let Some((data, rows, cols)) = source.get_tensor(&key) {
                        let len = write_floats(&mut up_file, &data, dtype)?;
                        entries.push(WeightEntry {
                            key,
                            kind: kind::TENSOR.into(),
                            shape: vec![rows, cols],
                            offset: up_offset,
                            length: len,
                            file: UP_WEIGHTS_BIN.into(),
                        });
                        up_offset += len;
                    }
                }
            } else {
                let up_key = arch.ffn_up_key(layer);
                if let Some((data, rows, cols)) = source.get_tensor(&up_key) {
                    let len = write_floats(&mut up_file, &data, dtype)?;
                    entries.push(WeightEntry {
                        key: up_key,
                        kind: kind::TENSOR.into(),
                        shape: vec![rows, cols],
                        offset: up_offset,
                        length: len,
                        file: UP_WEIGHTS_BIN.into(),
                    });
                    up_offset += len;
                }

                let down_key = arch.ffn_down_key(layer);
                if let Some((data, rows, cols)) = source.get_tensor(&down_key) {
                    let len = write_floats(&mut down_file, &data, dtype)?;
                    entries.push(WeightEntry {
                        key: down_key,
                        kind: kind::TENSOR.into(),
                        shape: vec![rows, cols],
                        offset: down_offset,
                        length: len,
                        file: DOWN_WEIGHTS_BIN.into(),
                    });
                    down_offset += len;
                }
            }

            callbacks.on_layer_done(COMP_UP_DOWN_WEIGHTS, layer, 0.0);
        }
        up_file.flush()?;
        down_file.flush()?;
    } // end if write_ffn

    // ── Norms ── (written whenever the level includes attention;
    // independent of `skip_attn`, which only drops projections)
    if write_norms {
        let norms_path = dir.join(NORMS_BIN);
        let mut norms_file = BufWriter::new(crate::fresh_file::create(&norms_path)?);
        let mut norms_offset: u64 = 0;

        // Per-layer norms
        for layer in 0..num_layers {
            let mut norm_keys: Vec<String> = [
                Some(arch.input_layernorm_key(layer)),
                Some(arch.post_attention_layernorm_key(layer)),
                arch.pre_feedforward_layernorm_key(layer),
                arch.post_feedforward_layernorm_key(layer),
                // Gemma 4 per-layer scalar multiplier. Returned by
                // arch as Option<String>; None on non-Gemma-4 archs.
                // Omitting it on the float writer silently broke
                // Gemma-4 inference the same way #49 broke E4B PLE.
                arch.layer_scalar_key(layer),
                // Gemma 4 per-layer embedding post-norm. Lives with
                // the per-layer norms so the loader sees it as a
                // standard `kind::VECTOR` entry.
                if arch.has_per_layer_embeddings() {
                    arch.post_per_layer_input_norm_key(layer)
                } else {
                    None
                },
            ]
            .into_iter()
            .flatten()
            .collect();

            // Hybrid MoE additions: the pre_2/post_1/post_2 weights plus
            // the outer post_feedforward_layernorm that wraps (h1+h2).
            if arch.is_hybrid_moe() {
                for k in [
                    arch.moe_pre_experts_norm_key(layer),
                    arch.moe_post_ffn1_norm_key(layer),
                    arch.moe_post_experts_norm_key(layer),
                    arch.moe_post_outer_norm_key(layer),
                ]
                .into_iter()
                .flatten()
                {
                    if !norm_keys.contains(&k) {
                        norm_keys.push(k);
                    }
                }
            }

            // Sub-layer norms (BitNet 1.58's `*_sub_norm.weight`) have no
            // entry in the standard norm-key list; without this they are
            // silently dropped at vindex-build time and the forward pass
            // loses a normalisation step. See BUG-infer-deadlock §5.4.
            for k in arch.sub_norm_keys(layer) {
                if !norm_keys.contains(&k) && source.get_vector(&k).is_some() {
                    norm_keys.push(k);
                }
            }

            for key in norm_keys {
                if let Some(data) = source.get_vector(&key) {
                    let bytes = crate::config::dtype::encode_floats(&data, dtype);
                    norms_file.write_all(&bytes)?;
                    entries.push(WeightEntry {
                        key,
                        kind: kind::VECTOR.into(),
                        shape: vec![data.len()],
                        offset: norms_offset,
                        length: bytes.len() as u64,
                        file: NORMS_BIN.into(),
                    });
                    norms_offset += bytes.len() as u64;
                }
            }
        }

        // Final norm, resolved through the accessor rather than a literal.
        // Every reader (`layer_graph::logits`, `predict`, `trace::vocab`,
        // `kquant_forward::cached`) uses `arch.final_norm_key()`, so a
        // hardcoded key here agrees only as long as no architecture
        // overrides it — at which point the writer would store under one
        // name and the reader look for another, and the final norm would
        // vanish silently. Same writer/reader split that lost the
        // attention biases (`docs/k3-funnel.md` §4.6.1).
        let final_norm_key = arch.final_norm_key().to_string();
        if let Some(data) = source.get_vector(&final_norm_key) {
            let bytes = crate::config::dtype::encode_floats(&data, dtype);
            norms_file.write_all(&bytes)?;
            entries.push(WeightEntry {
                key: final_norm_key.clone(),
                kind: kind::VECTOR.into(),
                shape: vec![data.len()],
                offset: norms_offset,
                length: bytes.len() as u64,
                file: NORMS_BIN.into(),
            });
            norms_offset += bytes.len() as u64;
        }

        // Gemma 4 PLE global projection norm (small vector). Pairs
        // with the per-layer post_per_layer_input_norm entries above.
        // Same layout as the Q4_K writer (see
        // `write_q4k/norms.rs::write_norms_and_router`).
        if let Some(key) = arch.per_layer_projection_norm_key() {
            if let Some(data) = source.get_vector(&key) {
                let bytes = crate::config::dtype::encode_floats(&data, dtype);
                norms_file.write_all(&bytes)?;
                entries.push(WeightEntry {
                    key,
                    kind: kind::VECTOR.into(),
                    shape: vec![data.len()],
                    offset: norms_offset,
                    length: bytes.len() as u64,
                    file: NORMS_BIN.into(),
                });
            }
        }
        norms_file.flush()?;
    }

    // ── PLE sidecar ── (Gemma 4 only — helper no-ops otherwise).
    // Mirrors the Q4_K writer so non-Q4 extracts capture the same
    // tensors the inference path expects in weights.tensors. Before
    // this, `larql extract --quant none` against E4B silently produced
    // a vindex with zero PLE entries → garbage INFER output (#49).
    super::super::ple_sidecar::write_ple_weights(source, dir, num_layers, &mut entries)?;

    // ── LM Head ── (skipped when level < Inference)
    if write_lm_head {
        if let Some((data, rows, cols)) = source.lm_head() {
            let lm_bytes = crate::config::dtype::encode_floats(&data, dtype);
            crate::fresh_file::write(&dir.join(LM_HEAD_BIN), &lm_bytes)?;
            entries.push(WeightEntry {
                key: "lm_head.weight".into(),
                kind: kind::TENSOR.into(),
                shape: vec![rows, cols],
                offset: 0,
                length: lm_bytes.len() as u64,
                file: LM_HEAD_BIN.into(),
            });
        }
    }

    // ── Manifest ──
    let manifest_json =
        serde_json::to_string_pretty(&entries).map_err(|e| VindexError::Parse(e.to_string()))?;
    crate::fresh_file::write(&dir.join(WEIGHT_MANIFEST_JSON), manifest_json)?;

    // ── Update index.json ──
    let config_path = dir.join(INDEX_JSON);
    let config_text = std::fs::read_to_string(&config_path)?;
    let mut config: VindexConfig =
        serde_json::from_str(&config_text).map_err(|e| VindexError::Parse(e.to_string()))?;

    config.has_model_weights = true;

    config.model_config = Some(VindexModelConfig::from_arch(arch));

    let config_json =
        serde_json::to_string_pretty(&config).map_err(|e| VindexError::Parse(e.to_string()))?;
    crate::fresh_file::write(&config_path, config_json)?;

    callbacks.on_stage_done(STAGE_MODEL_WEIGHTS, start.elapsed().as_secs_f64() * 1000.0);
    Ok(())
}
