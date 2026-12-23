//! Writing whole files, and reading them back to verify them.

use super::*;

/// **The round trip, through the independent reader.** Emit a file
/// from plans and resolved metadata, parse it back with `GgufFile` —
/// the reader written for foreign GGUFs — and verify. Then hand the
/// verifier wrong expectations and require it to name every defect.
#[test]
fn an_emitted_file_verifies_exactly_and_wrong_expectations_are_named() {
    use super::super::super::metadata::{MetaKey, MetaValue};

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("out.gguf");

    let metadata = metadata_to_gguf(&[
        MetaKey {
            key: "general.architecture".into(),
            value: MetaValue::Str("qwen35".into()),
            derived_from: "target constant",
        },
        MetaKey {
            key: "qwen35.block_count".into(),
            value: MetaValue::U32(2),
            derived_from: "component.num_layers",
        },
        MetaKey {
            key: "qwen35.rope.dimension_sections".into(),
            value: MetaValue::ArrU32(vec![11, 11, 10, 0]),
            derived_from: "layer position.section",
        },
    ]);

    // Three plans, three encodings: F32 passthrough, BF16 matrix, NVFP4.
    let f32_data: Vec<u8> = [1.0f32, 2.0, 3.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let bf16_data: Vec<u8> = (0..6)
        .flat_map(|i| f32_to_bf16(i as f32).to_le_bytes())
        .collect();
    let nv_values: Vec<f32> = (0..2 * 64).map(|i| (i as f32 - 64.0) / 9.0).collect();
    let nv = quantize(&nv_values, 2, 64).unwrap();
    let nv_payload = encode(&nv, &PackLayout::derive(&[2, 64], "nv").unwrap(), "nv").unwrap();

    let plans = vec![
        LoweredTensorPlan::new(
            "a",
            "output.weight",
            RepresentationKind::F32,
            TYPE_F32,
            vec![3],
            vec![],
            vec![],
            None,
        )
        .unwrap(),
        LoweredTensorPlan::new(
            "b",
            "blk.0.ffn_up.weight",
            RepresentationKind::Bf16,
            TYPE_BF16,
            vec![2, 3],
            vec![],
            vec![],
            None,
        )
        .unwrap(),
        LoweredTensorPlan::new(
            "c",
            "blk.0.ffn_down.weight",
            RepresentationKind::Nvfp4,
            TYPE_NVFP4,
            vec![2, 64],
            vec![],
            vec![],
            Some("blk.0.ffn_down.scale".into()),
        )
        .unwrap(),
    ];

    let mut open = |source: &str| -> std::io::Result<Box<dyn std::io::Read>> {
        let bytes = match source {
            "a" => f32_data.clone(),
            "b" => bf16_data.clone(),
            "c" => nv_payload.clone(),
            other => panic!("no source `{other}`"),
        };
        Ok(Box::new(std::io::Cursor::new(bytes)))
    };
    let report = emit_gguf(&metadata, &plans, &mut open, &path).unwrap();
    assert_eq!(report.tensors, 3);
    assert_eq!(report.scale_siblings, 1);

    // The independent reader agrees with everything.
    let ok = verify_emitted(&path, &metadata, &plans, &["output.weight"]).unwrap();
    assert_eq!(ok.tensors, 4, "three planned tensors and one scale sibling");
    assert_eq!(ok.nvfp4_tensors, 1);
    assert_eq!(ok.metadata_keys, 3);

    // The scale sibling holds the pack's own tensor scale, exactly.
    let gguf = larql_models::loading::gguf::GgufFile::open(&path).unwrap();
    let scale_info = gguf
        .tensor_infos
        .iter()
        .find(|t| t.name() == "blk.0.ffn_down.scale")
        .unwrap();
    let bytes = std::fs::read(&path).unwrap();
    let at = (gguf.data_offset + scale_info.offset()) as usize;
    let scale = f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
    assert_eq!(scale, nv.tensor_scale);

    // Wrong expectations are named, all of them.
    let mut foreign = plans.clone();
    foreign[1].target_shape = vec![3, 3];
    foreign.pop();
    let wrong = verify_emitted(&path, &metadata, &foreign, &["missing.weight"]).unwrap_err();
    let text = wrong.join("\n");
    assert!(
        text.contains("blk.0.ffn_up.weight") && text.contains("[3, 3]"),
        "{text}"
    );
    assert!(
        text.contains("blk.0.ffn_down.weight"),
        "unplanned tensor named: {text}"
    );
    assert!(text.contains("missing.weight"), "{text}");

    let mut altered = metadata.clone();
    altered[1].1 = GgufValue::U32(64);
    let wrong = verify_emitted(&path, &altered, &plans, &[]).unwrap_err();
    assert!(
        wrong.iter().any(|w| w.contains("qwen35.block_count")),
        "{wrong:?}"
    );
}

/// A plan that declares one length and produces another is refused at
/// the byte it happens — the offsets are already committed.
#[test]
fn a_short_write_is_refused_loudly() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("short.gguf");
    let plans = vec![LoweredTensorPlan::new(
        "a",
        "t.weight",
        RepresentationKind::F32,
        TYPE_F32,
        vec![4],
        vec![],
        vec![],
        None,
    )
    .unwrap()];
    let mut open = |_: &str| -> std::io::Result<Box<dyn std::io::Read>> {
        Ok(Box::new(std::io::Cursor::new(vec![0u8; 8]))) // 8 bytes, plan says 16
    };
    let err = emit_gguf(&[], &plans, &mut open, &path).unwrap_err();
    assert!(err.to_string().contains("declared"), "{err}");
}

/// A ggml type the emitter has no length rule for is refused before
/// the file's offsets are committed — and nothing is written.
#[test]
fn a_target_type_the_emitter_cannot_express_is_refused_before_writing() {
    const UNDEFINED_TYPE: u32 = u32::MAX;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("x.gguf");
    let plans = vec![plan(
        vec![4],
        RepresentationKind::F32,
        UNDEFINED_TYPE,
        vec![],
        vec![],
        None,
    )];
    let mut open = |_: &str| -> std::io::Result<Box<dyn std::io::Read>> {
        panic!("no payload is read for a plan that cannot be laid out")
    };
    let err = emit_gguf(&[], &plans, &mut open, &path)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains(&format!("ggml type {UNDEFINED_TYPE}")),
        "{err}"
    );
    assert!(!path.exists());
}

/// **Arithmetic goes through the emitter, not around it.** A plan with
/// a value transform is buffered and lowered — the file holds the
/// transformed numbers, re-read from disk. And a plan that names a
/// scale sibling its source cannot supply (only NVFP4 packs carry a
/// tensor scale) is refused, naming the plan, rather than writing a
/// zero scale.
#[test]
fn transformed_plans_are_lowered_in_the_file_and_an_unsuppliable_sibling_is_refused() {
    const OFFSET: f32 = 1.0;
    let source = [0.25f32, -1.0, 0.5];
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("norm.gguf");
    let norm = plan(
        vec![source.len() as u64],
        RepresentationKind::F32,
        TYPE_F32,
        vec![],
        vec![ValueTransform::ApplyWeightOffset(OFFSET)],
        None,
    );
    let mut open = |_: &str| -> std::io::Result<Box<dyn std::io::Read>> {
        Ok(Box::new(std::io::Cursor::new(f32_bytes(source))))
    };
    emit_gguf(&[], std::slice::from_ref(&norm), &mut open, &path).unwrap();
    let gguf = GgufFile::open(&path).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    let at = (gguf.data_offset + gguf.tensor_infos[0].offset()) as usize;
    let got: Vec<f32> = bytes[at..at + source.len() * 4]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(got, source.map(|v| v + OFFSET));

    let mut sibling = norm;
    sibling.scale_tensor = Some("t.scale".into());
    let err = emit_gguf(&[], &[sibling], &mut open, &dir.path().join("s.gguf"))
        .unwrap_err()
        .to_string();
    assert!(err.contains("names a scale sibling"), "{err}");
    assert!(
        err.contains("t.weight"),
        "the refusal names the plan: {err}"
    );
}

/// The verifier's remaining defect classes, each named: an unreadable
/// file, metadata missing from or extra to the file, a type the file
/// disagrees on, a planned tensor the file lacks, and an NVFP4 plan
/// whose scale sibling is absent or was never planned.
#[test]
fn every_class_of_verify_defect_is_named() {
    let dir = tempfile::tempdir().unwrap();

    let not_gguf = dir.path().join("not.gguf");
    std::fs::write(&not_gguf, b"not a gguf").unwrap();
    let wrong = verify_emitted(&not_gguf, &[], &[], &[]).unwrap_err();
    assert!(wrong[0].starts_with("parse:"), "{wrong:?}");

    let path = dir.path().join("one.gguf");
    let metadata = vec![("k".to_string(), GgufValue::U32(1))];
    let f32_plan = plan(
        vec![2],
        RepresentationKind::F32,
        TYPE_F32,
        vec![],
        vec![],
        None,
    );
    let mut open = |_: &str| -> std::io::Result<Box<dyn std::io::Read>> {
        Ok(Box::new(std::io::Cursor::new(f32_bytes([1.0, 2.0]))))
    };
    emit_gguf(&metadata, std::slice::from_ref(&f32_plan), &mut open, &path).unwrap();

    // Metadata both directions: one resolved key absent, one file key
    // never resolved.
    let other = vec![("other".to_string(), GgufValue::U32(1))];
    let text = verify_emitted(&path, &other, std::slice::from_ref(&f32_plan), &[])
        .unwrap_err()
        .join("\n");
    assert!(text.contains("`other` is missing from the file"), "{text}");
    assert!(
        text.contains("`k` appears in the file but was never resolved"),
        "{text}"
    );

    // A type disagreement, and a planned tensor the file never got.
    let mut retyped = f32_plan.clone();
    retyped.target_type = TYPE_BF16;
    let mut absent = f32_plan.clone();
    absent.target_name = "absent.weight".into();
    let text = verify_emitted(&path, &metadata, &[retyped, absent], &[])
        .unwrap_err()
        .join("\n");
    assert!(
        text.contains(&format!(
            "ggml type {TYPE_F32} in the file but the plan says {TYPE_BF16}"
        )),
        "{text}"
    );
    assert!(
        text.contains("planned tensor `absent.weight` is missing"),
        "{text}"
    );

    // NVFP4 travels with its sibling: one whose sibling the file lacks,
    // one planned without any.
    let mut lost = f32_plan.clone();
    lost.target_name = "lost.weight".into();
    lost.target_type = TYPE_NVFP4;
    lost.scale_tensor = Some("lost.scale".into());
    let mut unscaled = f32_plan;
    unscaled.target_type = TYPE_NVFP4;
    let text = verify_emitted(&path, &metadata, &[unscaled, lost], &[])
        .unwrap_err()
        .join("\n");
    assert!(
        text.contains("NVFP4 `lost.weight` lost its sibling `lost.scale`"),
        "{text}"
    );
    assert!(
        text.contains("NVFP4 `t.weight` was planned without a scale sibling"),
        "{text}"
    );
}
