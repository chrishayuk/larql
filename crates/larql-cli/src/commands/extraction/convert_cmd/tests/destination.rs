//! A conversion never writes into a directory that already holds a vindex.

use super::super::*;

const BASE_BYTES: &[u8] = b"weights another vindex still needs";

#[test]
fn conversions_refuse_an_output_that_holds_another_vindex() {
    let root = tempfile::tempdir().unwrap();
    let (base, output) = (root.path().join("base.bin"), root.path().join("out"));
    std::fs::write(&base, BASE_BYTES).unwrap();
    std::fs::create_dir(&output).unwrap();
    std::fs::hard_link(&base, output.join(GATE_VECTORS_BIN)).unwrap();
    // Refused before the source is opened, so it need not be a model.
    let input = root.path().join("model");
    std::fs::create_dir(&input).unwrap();

    let level = || "browse".to_string();
    for command in [
        ConvertCommand::GgufToVindex {
            input: input.clone(),
            output: output.clone(),
            level: level(),
            f16: false,
            keep_quant: false,
            dense_only: false,
        },
        ConvertCommand::SafetensorsToVindex {
            input: input.clone(),
            output: output.clone(),
            level: level(),
            f16: false,
        },
    ] {
        let err = run(ConvertArgs { command }).unwrap_err();
        assert!(err.to_string().contains("not empty"), "{err}");
        assert_eq!(std::fs::read(&base).unwrap(), BASE_BYTES);
    }
}
