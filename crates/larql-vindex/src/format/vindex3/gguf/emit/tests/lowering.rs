//! Value arithmetic, squeezes, and what each lowering path refuses.

use super::*;

/// **Value arithmetic computes in f32 and stores its exact result.**
#[test]
fn value_transforms_store_the_exact_f32_result() {
    let a_log: [f32; 4] = [0.5, -1.25, 2.0, -0.0078125];
    let bytes: Vec<u8> = a_log
        .iter()
        .flat_map(|v| f32_to_bf16(*v).to_le_bytes())
        .collect();
    let p = plan(
        vec![4],
        RepresentationKind::Bf16,
        TYPE_F32,
        vec![],
        vec![ValueTransform::MaterializeLogDecay],
        None,
    );
    let out = lower_unquantised(&p, bytes).unwrap();
    for (i, v) in a_log.iter().enumerate() {
        let want = -(bf16_to_f32(f32_to_bf16(*v))).exp();
        let got = f32::from_le_bytes(out[i * 4..i * 4 + 4].try_into().unwrap());
        assert_eq!(got.to_bits(), want.to_bits(), "element {i} is bit-exact");
    }

    // The norm offset folds the declared number.
    let w = [0.25f32, -1.0, 0.0];
    let bytes: Vec<u8> = w
        .iter()
        .flat_map(|v| f32_to_bf16(*v).to_le_bytes())
        .collect();
    let p = plan(
        vec![3],
        RepresentationKind::Bf16,
        TYPE_F32,
        vec![],
        vec![ValueTransform::ApplyWeightOffset(1.0)],
        None,
    );
    let out = lower_unquantised(&p, bytes).unwrap();
    for (i, v) in w.iter().enumerate() {
        let got = f32::from_le_bytes(out[i * 4..i * 4 + 4].try_into().unwrap());
        assert_eq!(got, v + 1.0);
    }

    // A lowering nobody defined refuses by name rather than inventing.
    let p = plan(
        vec![2, 2],
        RepresentationKind::Bf16,
        TYPE_BF16,
        vec![],
        vec![ValueTransform::ApplyWeightOffset(1.0)],
        None,
    );
    let err = lower_unquantised(&p, vec![0u8; 8]).unwrap_err().to_string();
    assert!(err.contains("no such lowering"), "{err}");
}

/// **A squeeze moves no byte.** The conv kernel's singleton channel
/// axis disappears from the shape; the payload is the source payload,
/// re-encoded F32 → F32 exactly.
#[test]
fn a_singleton_squeeze_changes_the_shape_and_not_one_byte() {
    const CHANNELS: usize = 3;
    const KERNEL: usize = 4;
    let source = f32_bytes((0..CHANNELS * KERNEL).map(|i| i as f32 - 5.5));
    let p = plan(
        vec![CHANNELS as u64, 1, KERNEL as u64],
        RepresentationKind::F32,
        TYPE_F32,
        vec![LayoutTransform::SqueezeSingletonAxis { axis: 1 }],
        vec![],
        None,
    );
    assert_eq!(p.target_shape, vec![CHANNELS as u64, KERNEL as u64]);
    assert_eq!(lower_unquantised(&p, source.clone()).unwrap(), source);
}

/// Each path refuses what it was not built to carry: an NVFP4 source on
/// the unquantised path, a non-matrix pack, and a squeeze on a pack.
#[test]
fn each_lowering_path_refuses_a_representation_it_does_not_define() {
    let p = plan(
        vec![2, 64],
        RepresentationKind::Nvfp4,
        TYPE_NVFP4,
        vec![],
        vec![],
        Some("t.scale"),
    );
    let err = lower_unquantised(&p, vec![]).unwrap_err().to_string();
    assert!(
        err.contains("unquantised path with an NVFP4 source"),
        "{err}"
    );

    let p = plan(
        vec![64],
        RepresentationKind::Nvfp4,
        TYPE_NVFP4,
        vec![],
        vec![],
        Some("t.scale"),
    );
    let err = lower_quantised(&p, &[]).unwrap_err().to_string();
    assert!(err.contains("defined for matrices"), "{err}");

    const COLS: usize = 64;
    let values: Vec<f32> = (0..COLS).map(|i| i as f32 / 8.0).collect();
    let matrix = quantize(&values, 1, COLS).unwrap();
    let payload = encode(&matrix, &PackLayout::derive(&[1, COLS], "t").unwrap(), "t").unwrap();
    let p = plan(
        vec![1, COLS as u64],
        RepresentationKind::Nvfp4,
        TYPE_NVFP4,
        vec![LayoutTransform::SqueezeSingletonAxis { axis: 0 }],
        vec![],
        Some("t.scale"),
    );
    let err = lower_quantised(&p, &payload).unwrap_err().to_string();
    assert!(err.contains("squeeze on a quantised pack"), "{err}");
}

/// The metadata re-spelling is one-to-one, every variant: nothing
/// added, renamed, or defaulted.
#[test]
fn metadata_is_respelled_variant_for_variant() {
    use super::super::super::metadata::{MetaKey, MetaValue};
    let table = [
        ("s", MetaValue::Str("qwen35".into())),
        ("u", MetaValue::U32(7)),
        ("f", MetaValue::F32(1e-6)),
        ("a", MetaValue::ArrU32(vec![1, 2])),
    ];
    let keys: Vec<MetaKey> = table
        .iter()
        .map(|(k, v)| MetaKey {
            key: k.to_string(),
            value: v.clone(),
            derived_from: "test",
        })
        .collect();
    assert_eq!(
        metadata_to_gguf(&keys),
        vec![
            ("s".to_string(), GgufValue::String("qwen35".into())),
            ("u".to_string(), GgufValue::U32(7)),
            ("f".to_string(), GgufValue::F32(1e-6)),
            (
                "a".to_string(),
                GgufValue::Array(vec![GgufValue::U32(1), GgufValue::U32(2)])
            ),
        ]
    );
}
