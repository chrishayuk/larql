//! `LoweredSession::new`: bind the container, resolve residents, and build every layer's lowering.

use crate::error::VindexError;
use crate::format::vindex3::opplan::exec::backend::WeightFormats;
use crate::format::vindex3::opplan::exec::operands::OperandStore;
use crate::format::vindex3::opplan::exec::weights::LoadedWeight;
use crate::format::vindex3::opplan::{ComponentOpPlan, PositionTableOp};
use larql_compute::backend::MatMul;
use larql_compute_metal::lowering::DeviceBuffer;
use larql_compute_metal::MetalBackend;
use larql_models::config::{InputPositionEncoding, PositionPolicy};
use resident::{
    resident_attn, resident_matrix, resident_norm, resident_vector, rope_inv_freq_table,
    rope_table_key, Ablation, LookupTable,
};
use routed::build_ffn;
use std::collections::HashMap;

#[allow(unused_imports)]
use super::*;

impl<'a> LoweredSession<'a> {
    /// Load every operand the plan consumes, once, resident on the
    /// device.
    /// `formats` is the plan's per-class policy, applied here rather
    /// than assumed: attention, FFN and head may each be resident in a
    /// different representation and still execute under one schedule.
    pub fn new(
        gpu: &'a MetalBackend,
        plan: &'a ComponentOpPlan,
        store: &OperandStore,
        formats: WeightFormats,
        max_positions: usize,
        keep: &mut Vec<LoadedWeight>,
    ) -> Result<Self, VindexError> {
        // YaRN, sinks and Q/K/V/O biases are lowered (A-9.4): the
        // amplitude rides slot 6 of the rope kernel, the sinks slot 10/11
        // of the attention kernel, the biases the `bias_add` kernel after
        // each projection, and a routed FFN through the served descriptor
        // MoE path (build_routed).
        //
        // The dense gate policy is checked by `ffn_activation`, layer by
        // layer, in the loop below — not by a blanket "is it plain
        // gating" scan here. That scan predated any dense policy having a
        // kernel; since K3-ACT-1 one does (`SituGlu` → the `situ_glu`
        // kernel) and one still does not (`ClampedGlu`, A-9.4), so the
        // question is no longer whether the policy is plain but whether
        // its combine has a kernel — which `ffn_activation` answers, in
        // one place, for both this pre-check and the encode. A policy
        // with no kernel still refuses BY NAME, naming its parameters.
        // Gemma 4's semantics are lowered (G4.3): K≡V binds the K matrix
        // as V, the V norm and the weighted Q/K norms ride the served
        // norm kernels, the proportional partial rotary rides a per-layer
        // table, the hybrid FFN is composed in `encode_stack`. What the
        // lowering still has no kernel for is refused, typed, here: a
        // rotary-width partial rotary (a prefix rotated as its own block)
        // and a gate activation other than SiLU / tanh-GELU.
        // FIRST, because it is the one refusal whose absence would not fail
        // loudly: see `refuse_unlowered_gate_source`.
        refuse_unlowered_gate_source(plan)?;
        refuse_unlowered_block(plan)?;
        plan_fields::refuse_unlowered_fields(plan)?;
        // No DeltaNet kernel exists on this path. Refuse the whole plan
        // rather than lower the 16 softmax layers of a 64-layer hybrid and
        // silently drop the other 48.
        if let Some(l) = plan.layers.iter().find(|l| l.attention.softmax().is_none()) {
            return Err(VindexError::Parse(format!(
                "layer {} carries `{}`, which this lowering has no kernel for; refusing",
                l.layer,
                l.attention.declared_name(),
            )));
        }
        if let Some(l) = plan.layers.iter().find(|l| {
            matches!(
                l.attention.softmax().map(|op| &op.position),
                // M-RoPE joins the refusal on the same ground: its
                // rotary block is prefix-shaped, and its per-slot axis
                // assignment is a second thing the rope kernel does not
                // express.
                Some(
                    PositionPolicy::PartialRope {
                        basis: larql_models::config::RotaryFrequencyBasis::RotaryWidth,
                        ..
                    } | PositionPolicy::MRope { .. }
                )
            )
        }) {
            return Err(VindexError::Parse(format!(
                "layer {} carries {:?}, whose prefix-block rotation the rope kernel does not \
                 express; refusing rather than rotating the whole head",
                l.layer,
                l.attention.softmax().map(|op| &op.position)
            )));
        }
        if let Some(l) = plan
            .layers
            .iter()
            .find(|l| l.layer_scale.is_some() && l.ffn.as_ref().and_then(|f| f.hybrid()).is_none())
        {
            return Err(VindexError::Parse(format!(
                "layer {} carries a layer scalar on a non-hybrid FFN, which the stack encoder \
                 applies only on the hybrid arm today; refusing",
                l.layer
            )));
        }
        // A residual-scale op (Granite `residual_multiplier`) rides the
        // attention and dense/hybrid FFN residual adds; the routed FFN's
        // served MoE path owns its own residual combine and has no slot
        // for it, so refuse rather than silently add the branch unscaled.
        if let Some(l) = plan.layers.iter().find(|l| {
            l.residual_scale.is_some()
                && matches!(
                    l.ffn,
                    Some(crate::format::vindex3::opplan::LayerFfn::Routed(_))
                )
        }) {
            return Err(VindexError::Parse(format!(
                "layer {} carries a residual scale on a routed FFN, whose served combine has \
                 no residual-scale slot; refusing",
                l.layer
            )));
        }
        for l in &plan.layers {
            let dense = match &l.ffn {
                Some(crate::format::vindex3::opplan::LayerFfn::Dense(op)) => Some(op.as_ref()),
                Some(crate::format::vindex3::opplan::LayerFfn::Hybrid(op)) => Some(&op.dense),
                Some(crate::format::vindex3::opplan::LayerFfn::Routed(_)) | None => None,
            };
            if let Some(op) = dense {
                ffn_activation(op)
                    .map_err(|e| VindexError::Parse(format!("layer {}: {e}", l.layer)))?;
            }
        }
        let embedding = plan
            .embedding
            .as_ref()
            .ok_or_else(|| VindexError::Parse("plan carries no embedding op".into()))?;
        let embed_table = store.load(&embedding.table)?;
        let hidden = embed_table.len() / embedding.vocab_size;
        // A judged embedding norm keeps the lookup on the host, and with it
        // the position row that is added after the norm.
        let gathered = embedding.norm.is_none();
        let embed_table = LookupTable::new(gpu, embed_table, hidden, gathered);
        let position_table = match &embedding.position {
            Some(op) => Some(position_table(gpu, store, op, hidden, gathered)?),
            None => None,
        };

        let mut layers = Vec::with_capacity(plan.layers.len());
        for layer in &plan.layers {
            let a = layer.attention.softmax().unwrap_or_else(|| {
                panic!(
                    "layer {} is not softmax; the lowering refused this plan in `new`",
                    layer.layer
                )
            });
            let kv_rows = a.num_kv_heads * a.head_dim;
            let zeros = vec![0.0f32; max_positions * kv_rows];
            // On a K≡V layer the plan's `v` IS the K operand: the same
            // bytes load through the same cache, so the V projection
            // binds the K matrix — the raw K projection lands in the V
            // slot before the key's own norm and rotation.
            // Q, K, V and O as slices of one allocation, in touch order,
            // where format and alignment admit it; otherwise four
            // separate residents, unchanged.
            let [q_m, k_m, v_m, o_m] = resident_attn(
                gpu,
                store,
                [&a.q, &a.k, &a.v, &a.o],
                formats.attention,
                keep,
            )?;
            layers.push(LayerResident {
                q: q_m,
                k: k_m,
                v: v_m,
                o: o_m,
                qk_norm: match &a.qk_norm {
                    Some(qk) => {
                        let q = resident_vector(gpu, store, Some(&qk.q))?.expect("q norm weight");
                        let k = resident_vector(gpu, store, Some(&qk.k))?.expect("k norm weight");
                        Some((q, k, qk.weight_offset))
                    }
                    None => None,
                },
                rope_key: rope_table_key(&a.position, a.head_dim),
                layer_scale: match &layer.layer_scale {
                    Some(op) => {
                        Some(store.load(op).and_then(|v| {
                            crate::format::vindex3::opplan::exec::layer_scalar_of(&v)
                        })?)
                    }
                    None => None,
                },
                q_bias: resident_vector(gpu, store, a.q_bias.as_ref())?,
                k_bias: resident_vector(gpu, store, a.k_bias.as_ref())?,
                v_bias: resident_vector(gpu, store, a.v_bias.as_ref())?,
                o_bias: resident_vector(gpu, store, a.o_bias.as_ref())?,
                sinks: resident_vector(gpu, store, a.sinks.as_ref().map(|s| &s.logits))?,
                gate: match &a.output_gate {
                    Some(g) => Some(resident_matrix(
                        gpu,
                        store,
                        &g.projection,
                        formats.attention,
                        keep,
                    )?),
                    None => None,
                },
                ffn: build_ffn(gpu, store, layer, formats, keep)?,
                // The Metal trunk applies a norm before attention. A
                // post-norm stack has none, and this path refuses rather
                // than lowering an identity norm that would read as one.
                pre_attn_norm: resident_norm(
                    gpu,
                    store,
                    layer.pre_attention_norm.as_ref().ok_or_else(|| {
                        VindexError::Parse(format!(
                            "layer {} carries no pre-attention norm (post-norm placement); the \
                             Metal trunk has no lowering for it",
                            layer.layer
                        ))
                    })?,
                )?,
                post_attn_norm: match &layer.post_attention_norm {
                    Some(op) => Some(resident_norm(gpu, store, op)?),
                    None => None,
                },
                pre_ffn_norm: resident_norm(
                    gpu,
                    store,
                    layer.pre_ffn_norm.as_ref().ok_or_else(|| {
                        VindexError::Parse(format!(
                            "layer {} carries no pre-FFN norm (mixer-only); the Metal \
                             lowering has no arm for it",
                            layer.layer
                        ))
                    })?,
                )?,
                post_ffn_norm: match &layer.post_ffn_norm {
                    Some(op) => Some(resident_norm(gpu, store, op)?),
                    None => None,
                },
                k_cache: gpu
                    .lowering_upload(&zeros)
                    .ok_or_else(|| VindexError::Parse("KV cache allocation failed".into()))?,
                v_cache: gpu
                    .lowering_upload(&zeros)
                    .ok_or_else(|| VindexError::Parse("KV cache allocation failed".into()))?,
            });
        }

        let final_norm = match &plan.final_norm {
            Some(op) => Some(resident_norm(gpu, store, op)?),
            None => None,
        };
        let (head, vocab, head_multiplier, head_softcap) = match &plan.output {
            Some(out) => {
                let m = resident_matrix(gpu, store, &out.projection, formats.head, keep)?;
                let v = m.rows;
                (
                    Some(m),
                    v,
                    out.multiplier.map(|m| m as f32),
                    out.softcapping,
                )
            }
            None => (None, 0, None, None),
        };

        // Scratch sized from the widest layer, allocated once.
        let max_q = plan
            .layers
            .iter()
            .filter_map(|l| l.attention.softmax())
            .map(|op| op.num_q_heads * op.head_dim)
            .max()
            .unwrap_or(hidden);
        let max_q_heads = plan
            .layers
            .iter()
            .filter_map(|l| l.attention.softmax())
            .map(|op| op.num_q_heads)
            .max()
            .unwrap_or(1);
        let splitk_widths = (max_q_heads, max_q);
        let (splitk_o, splitk_ml) =
            larql_compute_metal::ops::kv_splitk::SplitKScratch::lens(1, max_q_heads, max_q);
        let splitk = [
            gpu.lowering_scratch(splitk_o),
            gpu.lowering_scratch(splitk_ml),
        ];
        let max_inter = plan
            .layers
            .iter()
            .filter_map(|l| {
                let ffn = l.ffn.as_ref()?;
                ffn.dense()
                    .map(|f| f.intermediate_size)
                    .or_else(|| ffn.hybrid().map(|h| h.dense.intermediate_size))
            })
            .max()
            .unwrap_or(hidden);
        // Slots 16 and 17 are both vocabulary-sized: the head writes raw
        // logits into one and the scaled/softcapped result into the
        // other. Sizing 16 as `hidden` made the readback fail closed —
        // `try_read_buffer_f32` refuses a buffer shorter than the
        // requested length, which is why this surfaced as "no output
        // head" rather than as garbage logits.
        let sizes = [
            hidden,
            hidden,
            hidden,
            max_q,
            max_q,
            max_q,
            hidden,
            hidden,
            hidden,
            max_inter,
            max_inter,
            max_inter,
            max_q,
            hidden,
            hidden,
            hidden,
            vocab.max(1),
            vocab.max(1),
        ];
        let mut scratch: Vec<DeviceBuffer> =
            sizes.iter().map(|n| gpu.lowering_scratch(*n)).collect();
        let scratch_widths = sizes.to_vec();
        // A hybrid layer's own intermediates (slots 18..24), and a zero
        // buffer for the expert combine's residual input.
        let has_hybrid = plan
            .layers
            .iter()
            .any(|l| l.ffn.as_ref().and_then(|f| f.hybrid()).is_some());
        if has_hybrid {
            for _ in 0..larql_compute_metal::lowering::stack::StackScratch::HYBRID_BUFFERS {
                scratch.push(gpu.lowering_scratch(hidden));
            }
            let zero = vec![0.0f32; hidden];
            scratch.push(
                gpu.lowering_upload(&zero)
                    .ok_or_else(|| VindexError::Parse("zero buffer upload failed".into()))?,
            );
        }

        // One inverse-frequency table per distinct rotary policy in the
        // plan — keyed on (theta, yarn-or-plain), so a YaRN layer's ramped
        // frequencies and a plain layer's `theta^(-2i/d)` never collide on
        // theta alone. The table matches the interpreter's exactly: plain
        // rope from `rope_rotate`, YaRN from `kernels::yarn_frequencies`.
        let mut inv_freq: HashMap<u64, DeviceBuffer> = HashMap::new();
        for layer in &plan.layers {
            let a = layer.attention.softmax().unwrap_or_else(|| {
                panic!(
                    "layer {} is not softmax; the lowering refused this plan in `new`",
                    layer.layer
                )
            });
            let key = rope_table_key(&a.position, a.head_dim);
            if let Some(key) = key {
                inv_freq.entry(key).or_insert_with(|| {
                    let table = rope_inv_freq_table(&a.position, a.head_dim);
                    gpu.lowering_upload(&table).expect("inv_freq upload")
                });
            }
        }

        // Residency bootstrap. Without it the driver's wired-page
        // collector un-wires weights that sit idle between submissions,
        // and a decode walking ~15 GB per token pays a re-wire on every
        // touch — measured at 10x on a large f16 working set. One command
        // buffer referencing everything re-wires it at memcpy speed, and
        // steps fast enough thereafter keep themselves wired.
        //
        // The slices are the same allocations `lowering_weight` cached on,
        // so this wires the buffers the stack will actually bind.
        let mut streams: Vec<&[u8]> = Vec::with_capacity(keep.len() * 2);
        for w in keep.iter() {
            match w {
                LoadedWeight::Nvfp4 { packed, scales, .. } => {
                    streams.push(packed.as_slice());
                    streams.push(scales.as_slice());
                }
                LoadedWeight::Mxfp4 { packed, scales } => {
                    streams.push(packed.as_slice());
                    streams.push(scales.as_slice());
                }
                LoadedWeight::F16(b) => streams.push(b.as_slice()),
                _ => {}
            }
        }
        let wiring = std::time::Instant::now();
        gpu.wire_resident(&streams);
        eprintln!(
            "wired {} weight streams in {:.1} s",
            streams.len(),
            wiring.elapsed().as_secs_f64()
        );

        // Argmax scratch sized for the head's vocabulary. The control arm
        // (`LARQL_LOWERED_HOST_ARGMAX=1`) keeps the argmax on the host so
        // the device kernel can be A/B'd under one power state.
        let host_argmax = std::env::var_os(HOST_ARGMAX_ENV).is_some();
        let argmax = (vocab > 0 && !host_argmax).then(|| {
            use larql_compute_metal::lowering::head::argmax_partials;
            let parts = argmax_partials(vocab);
            [
                gpu.lowering_scratch(parts),
                gpu.lowering_scratch(parts),
                gpu.lowering_scratch(1),
                gpu.lowering_scratch(1),
            ]
        });
        Ok(Self {
            gpu,
            plan,
            hidden,
            embed_table,
            position_table,
            layers,
            final_norm,
            head,
            head_multiplier,
            head_softcap,
            vocab,
            scratch,
            inv_freq,
            position: 0,
            ablate: Ablation::from_env(),
            ledger: None,
            verify_ledger: None,
            last_gpu_ms: 0.0,
            last_encode_ms: 0.0,
            prepared: None,
            max_positions,
            argmax,
            last_device_id: None,
            decode_chain: false,
            first_read_position: 0,
            submissions: 0,
            refused_routes: 0,
            scratch_widths,
            verify: None,
            splitk,
            splitk_widths,
        })
    }
}

/// Refuse an output gate this lowering does not bind correctly.
///
/// The lowered encoder applies the gate as its own matrix on the attention input
/// (`GateSource::AttentionInput`). A gate taken from the fused query projection
/// (`GateSource::FusedQueryProjection`, Qwen3.5 and Qwen3.8: per-head interleaved `[q_h | gate_h]` rows of
/// `q_proj`) has no separate operand, and the op names `q_proj` as its projection. Binding that here would
/// compute `sigmoid(q_proj · x)` over the wrong rows and produce plausible-looking, wrong output, with no
/// refusal anywhere downstream. Every other refusal in [`LoweredSession::new`] is for a kernel that does not
/// exist; this one is for a binding that would exist and be wrong, so it is checked explicitly, by source,
/// and before the others, so that lifting any of them cannot expose it.
pub(super) fn refuse_unlowered_gate_source(plan: &ComponentOpPlan) -> Result<(), VindexError> {
    use larql_models::config::GateSource;
    let wrong = plan.layers.iter().find_map(|l| {
        let gate = l.attention.softmax()?.output_gate.as_ref()?;
        (gate.spec.source != GateSource::AttentionInput).then_some((l.layer, gate.spec.source))
    });
    match wrong {
        Some((layer, source)) => Err(VindexError::Parse(format!(
            "layer {layer}: the output gate is read from {source:?}, and this lowering binds a gate only as \
             its own matrix on the attention input; refusing rather than gating with the wrong rows"
        ))),
        None => Ok(()),
    }
}

/// Load the learned input position table: `[rows, hidden]`, one row per
/// position the model can encode.
fn position_table(
    gpu: &MetalBackend,
    store: &OperandStore,
    op: &PositionTableOp,
    hidden: usize,
    gathered: bool,
) -> Result<LookupTable, VindexError> {
    let PositionTableOp { encoding, table } = op;
    let InputPositionEncoding::LearnedAbsolute { max_positions } = *encoding;
    let table = store.load(table)?;
    if table.len() != max_positions * hidden {
        return Err(VindexError::Parse(format!(
            "the learned input position table holds {} values, not the declared \
             {max_positions} rows of {hidden}",
            table.len()
        )));
    }
    Ok(LookupTable::new(gpu, table, hidden, gathered))
}

/// Refuse a block that is not the sequential, branch-normed one: this
/// lowering would run a different program from the declared one, with
/// finite and plausible output.
fn refuse_unlowered_block(plan: &ComponentOpPlan) -> Result<(), VindexError> {
    match plan
        .layers
        .iter()
        .find_map(|l| l.block_departure().map(|d| (l.layer, d)))
    {
        Some((layer, departure)) => Err(VindexError::Parse(format!(
            "layer {layer} {departure}, which this lowering does not express; refusing"
        ))),
        None => Ok(()),
    }
}
