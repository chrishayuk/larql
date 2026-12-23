use super::*;
use clap::Parser;

#[derive(Parser)]
struct Cli {
    #[command(flatten)]
    args: ExtractIndexArgs,
}

const BASE_BYTES: &[u8] = b"weights another vindex still needs";

/// Every route refuses an output that holds another vindex's hard-linked
/// files, before it resolves or reads its source.
#[test]
fn no_route_extracts_over_an_existing_vindex() {
    let root = tempfile::tempdir().unwrap();
    let (base, out) = (root.path().join("base.bin"), root.path().join("out"));
    std::fs::write(&base, BASE_BYTES).unwrap();
    std::fs::create_dir(&out).unwrap();
    std::fs::hard_link(&base, out.join(GATE_VECTORS_BIN)).unwrap();
    let vectors = root.path().join("vectors");
    std::fs::create_dir(&vectors).unwrap();

    let (out, vectors) = (out.to_str().unwrap(), vectors.to_str().unwrap());
    for (generation, source) in [
        ("v2", vec!["absent-org/absent-model"]),
        ("v2", vec![vectors]),
        ("v2", vec!["--from-vectors", vectors]),
        ("v3", vec!["absent-org/absent-model"]),
        ("v3", vec![vectors]),
    ] {
        let mut argv = vec!["extract", "--generation", generation, "-o", out];
        argv.extend(&source);
        let err = run(Cli::try_parse_from(argv).unwrap().args).unwrap_err();
        assert!(err.to_string().contains("not empty"), "{source:?}: {err}");
        assert_eq!(std::fs::read(&base).unwrap(), BASE_BYTES);
    }
}
