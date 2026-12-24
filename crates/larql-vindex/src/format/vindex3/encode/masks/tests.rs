//! Each mask contract arm, against an in-memory source.

use std::collections::BTreeMap;

use super::*;

/// The head width the rotary contract is checked under.
const HEAD_DIM: usize = 16;

/// A source serving named payloads from memory.
struct Memory(BTreeMap<String, Vec<u8>>);

impl TensorSource for Memory {
    fn stream_payload(
        &self,
        name: &str,
        write: &mut dyn std::io::Write,
        observe: &mut dyn FnMut(&[u8]),
    ) -> Result<u64, VindexError> {
        let bytes = self
            .0
            .get(name)
            .ok_or_else(|| VindexError::Parse(format!("no `{name}`")))?;
        observe(bytes);
        write.write_all(bytes)?;
        Ok(bytes.len() as u64)
    }
}

fn policy(span: &str, window: Option<usize>) -> AttentionLayerPolicy {
    let mut json = serde_json::json!({
        "operator": "softmax", "span": span, "position": {"kind": "none"}
    });
    if let Some(w) = window {
        json["window"] = serde_json::json!(w);
    }
    serde_json::from_value(json).unwrap()
}

fn buffer(name: &str, kind: BufferKind, dtype: &str, shape: &[usize]) -> ExcludedTensor {
    ExcludedTensor {
        name: name.into(),
        dtype: dtype.into(),
        shape: shape.to_vec(),
        reason: "test".into(),
        kind,
    }
}

fn mask(n: usize, visible: impl Fn(usize, usize) -> bool) -> Vec<f32> {
    (0..n * n)
        .map(|e| f32::from(u8::from(visible(e / n, e % n))))
        .collect()
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn run(buf: &ExcludedTensor, table: &[AttentionLayerPolicy], bytes: Vec<u8>) -> Result<(), String> {
    let source = Memory(BTreeMap::from([(buf.name.clone(), bytes)]));
    check_one(buf, Some(table), Some(HEAD_DIM), &source)
}

#[test]
fn causal_and_sliding_masks_check_against_the_declared_span() {
    let n = 5;
    let full = [policy("full", None)];
    let causal = buffer(
        "h.0.attn.bias",
        BufferKind::CausalMask,
        "F32",
        &[1, 1, n, n],
    );
    assert!(run(&causal, &full, f32_bytes(&mask(n, |i, j| j <= i))).is_ok());
    let err = run(&causal, &full, f32_bytes(&mask(n, |_, _| true))).unwrap_err();
    assert!(err.contains("query 0, key 1"), "{err}");

    let sliding = [policy("full", None), policy("sliding", Some(2))];
    let local = buffer("h.1.attn.bias", BufferKind::CausalMask, "U8", &[1, 1, n, n]);
    let bytes: Vec<u8> = mask(n, |i, j| j <= i && j + 2 > i)
        .iter()
        .map(|v| *v as u8)
        .collect();
    assert!(run(&local, &sliding, bytes).is_ok());
}

#[test]
fn a_mask_that_cannot_be_checked_refuses() {
    let n = 2;
    let full = [policy("full", None)];
    let bytes = || f32_bytes(&mask(n, |i, j| j <= i));
    // A non-square shape, a name with no layer, a layer with no span.
    let flat = buffer("h.0.attn.bias", BufferKind::CausalMask, "F32", &[n, n]);
    assert!(run(&flat, &full, bytes())
        .unwrap_err()
        .contains("[1, 1, n, n]"));
    let unlayered = buffer("attn.bias", BufferKind::CausalMask, "F32", &[1, 1, n, n]);
    assert!(run(&unlayered, &full, bytes())
        .unwrap_err()
        .contains("names no layer"));
    let past = buffer(
        "h.3.attn.bias",
        BufferKind::CausalMask,
        "F32",
        &[1, 1, n, n],
    );
    assert!(run(&past, &full, bytes())
        .unwrap_err()
        .contains("no declared attention span"));
    // A sliding layer with no window has no mask form.
    let windowless = [policy("sliding", None)];
    let zero = buffer(
        "h.0.attn.bias",
        BufferKind::CausalMask,
        "F32",
        &[1, 1, n, n],
    );
    assert!(run(&zero, &windowless, bytes())
        .unwrap_err()
        .contains("no mask form"));
    // An unreadable dtype, and a payload the source does not hold.
    let wide = buffer(
        "h.0.attn.bias",
        BufferKind::CausalMask,
        "I64",
        &[1, 1, n, n],
    );
    assert!(run(&wide, &full, vec![0; 32])
        .unwrap_err()
        .contains("not a mask dtype"));
    let source = Memory(BTreeMap::new());
    assert!(check_one(&zero, Some(&full), Some(HEAD_DIM), &source).is_err());
}

#[test]
fn a_fill_must_drive_masked_weight_to_zero() {
    let full = [policy("full", None)];
    let fill = buffer("h.0.attn.masked_bias", BufferKind::MaskFill, "F32", &[]);
    assert!(run(&fill, &full, f32_bytes(&[-1e4])).is_ok());
    assert!(run(&fill, &full, f32_bytes(&[-1.0]))
        .unwrap_err()
        .contains("would keep weight"));
    assert!(run(&fill, &full, f32_bytes(&[-1e4, -1e4]))
        .unwrap_err()
        .contains("one value"));
    // Half-precision fills decode exactly.
    let half = buffer("h.0.attn.masked_bias", BufferKind::MaskFill, "BF16", &[]);
    // A BF16 copy of -1e4 rounds to -9984, still far past the ceiling.
    assert!(run(&half, &full, (0xc61cu16).to_le_bytes().to_vec()).is_ok());
    let f16 = buffer("h.0.attn.masked_bias", BufferKind::MaskFill, "F16", &[]);
    assert!(run(&f16, &full, (0xfbffu16).to_le_bytes().to_vec()).is_ok()); // -65504
    let i8 = buffer("h.0.attn.masked_bias", BufferKind::MaskFill, "I8", &[]);
    assert!(run(&i8, &full, vec![0x80]).is_err()); // -128: too weak
}

const ROTARY_BASE: f64 = 10_000.0;
const ROTARY_SHARE: f64 = 0.25;

/// A layer that rotates `share` of each head.
fn rotating(share: f64) -> [AttentionLayerPolicy; 1] {
    let mut p = policy("full", None);
    p.position = PositionPolicy::PartialRope {
        theta: ROTARY_BASE,
        rotary_fraction: share,
        basis: RotaryFrequencyBasis::RotaryWidth,
    };
    [p]
}

/// `base^(-2i/width)`, as a rotary module registers it.
fn frequencies(base: f64, width: usize) -> Vec<f32> {
    (0..width / 2)
        .map(|i| base.powf(-2.0 * i as f64 / width as f64) as f32)
        .collect()
}

#[test]
fn stored_rotary_frequencies_must_be_the_declared_rotation() {
    let width = (HEAD_DIM as f64 * ROTARY_SHARE) as usize;
    let name = "h.0.rotary_emb.inv_freq";
    let named = |dtype: &str| buffer(name, BufferKind::RotaryFrequencies, dtype, &[width / 2]);
    let partial = rotating(ROTARY_SHARE);
    let stored = frequencies(ROTARY_BASE, width);
    assert!(run(&named("F32"), &partial, f32_bytes(&stored)).is_ok());

    // A copy rounded to half precision is still the declared rotation.
    let half: Vec<u8> = stored
        .iter()
        .flat_map(|v| larql_models::quant::half::f32_to_f16_nearest(*v).to_le_bytes())
        .collect();
    assert!(run(&named("F16"), &partial, half.clone()).is_ok());
    // The same rounding claimed as full precision is not.
    let widened: Vec<f32> = decode("F16", &half).unwrap();
    assert!(run(&named("F32"), &partial, f32_bytes(&widened)).is_err());

    // A whole-head rotation is checked over the whole head.
    let mut whole = rotating(ROTARY_SHARE);
    whole[0].position = PositionPolicy::Rope { theta: ROTARY_BASE };
    let all = frequencies(ROTARY_BASE, HEAD_DIM);
    assert!(run(&named("F32"), &whole, f32_bytes(&all)).is_ok());

    let refused = |table: &[AttentionLayerPolicy], dtype: &str, bytes: Vec<u8>, why: &str| {
        let err = run(&named(dtype), table, bytes).unwrap_err();
        assert!(err.contains(why), "{err}");
    };
    // Another base, another width, a NaN, no rotation, an odd dtype.
    let other_base = frequencies(ROTARY_BASE / 2.0, width);
    refused(&partial, "F32", f32_bytes(&other_base), "the declared base");
    refused(&partial, "F32", f32_bytes(&all), "stored frequencies");
    refused(&partial, "F32", f32_bytes(&[1.0, f32::NAN]), "is NaN");
    let still = [policy("full", None)];
    refused(&still, "F32", f32_bytes(&stored), "no frequency form");
    refused(&partial, "U8", vec![1, 0], "not a frequency dtype");
    // A bfloat16 copy is held to its own rounding.
    let nearest = |v: &f32| ((v.to_bits() + (1 << 15)) >> 16) as u16;
    let brain = stored
        .iter()
        .flat_map(|v| nearest(v).to_le_bytes())
        .collect();
    assert!(run(&named("BF16"), &partial, brain).is_ok());
    // Rounded to bf16 in training, then saved wider: 0.01 becomes
    // 0.010009765625, further off than F16's own rounding would leave it.
    let wider: Vec<f32> = stored
        .iter()
        .map(|v| f32::from_bits(u32::from(nearest(v)) << 16))
        .collect();
    assert!(run(&named("F32"), &partial, f32_bytes(&wider)).is_ok());

    // Nothing to answer for it: no layer, a layer past the table, no width.
    let unlayered = buffer("inv_freq", BufferKind::RotaryFrequencies, "F32", &[2]);
    let past = buffer("h.3.inv_freq", BufferKind::RotaryFrequencies, "F32", &[2]);
    let bytes = || f32_bytes(&stored);
    assert!(run(&unlayered, &partial, bytes())
        .unwrap_err()
        .contains("names no layer"));
    assert!(run(&past, &partial, bytes())
        .unwrap_err()
        .contains("position policy"));
    let source = Memory(BTreeMap::from([(name.to_string(), bytes())]));
    let err = check_one(&named("F32"), Some(&partial), None, &source).unwrap_err();
    assert!(err.contains("no head width"), "{err}");
}

#[test]
fn every_excluded_buffer_of_every_artifact_is_checked_or_refused() {
    use crate::format::vindex3::fixtures_gpt2::{miniature_gpt2, GPT2_LAYERS};
    let dir = tempfile::tempdir().unwrap();
    miniature_gpt2(dir.path());
    let inventory = larql_models::inventory::build_inventory(dir.path()).unwrap();
    let named = [("target".to_string(), inventory)];
    let plan = crate::format::vindex3::plan::plan_system(&named);
    let source = super::super::source::ArtifactSource::open(dir.path()).unwrap();
    let sources: BTreeMap<&str, &dyn TensorSource> = BTreeMap::from([("target", &source as _)]);
    assert_eq!(
        check_excluded_buffers(&plan.graph, &named, &sources).unwrap(),
        2 * GPT2_LAYERS
    );
    // An artifact with excluded buffers and no payload source refuses.
    let empty: BTreeMap<&str, &dyn TensorSource> = BTreeMap::new();
    assert!(check_excluded_buffers(&plan.graph, &named, &empty).is_err());
}
