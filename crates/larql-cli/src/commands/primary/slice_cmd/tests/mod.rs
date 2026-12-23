//! Parts, presets and levels, and what a slice declares about itself.

use super::*;

mod loading;

#[test]
fn part_parse_aliases() {
    assert_eq!(Part::parse("attn"), Some(Part::Attn));
    assert_eq!(Part::parse("attention"), Some(Part::Attn));
    assert_eq!(Part::parse("Embeddings"), Some(Part::Embed));
    assert_eq!(Part::parse("unknown"), None);
}

#[test]
fn attn_matches_quant_variants() {
    assert!(Part::Attn.matches(ATTN_WEIGHTS_BIN));
    assert!(Part::Attn.matches(ATTN_WEIGHTS_Q4_BIN));
    assert!(Part::Attn.matches(ATTN_WEIGHTS_KQUANT_BIN));
    assert!(Part::Attn.matches(ATTN_WEIGHTS_KQUANT_MANIFEST_JSON));
    assert!(Part::Attn.matches(LEGACY_ATTN_WEIGHTS_Q4K_BIN));
    assert!(Part::Attn.matches(LEGACY_ATTN_WEIGHTS_Q4K_MANIFEST_JSON));
    assert!(!Part::Attn.matches(GATE_VECTORS_BIN));
}

#[test]
fn ffn_matches_interleaved_and_hidden_major() {
    assert!(Part::Ffn.matches(INTERLEAVED_BIN));
    assert!(Part::Ffn.matches(INTERLEAVED_KQUANT_BIN));
    assert!(Part::Ffn.matches(LEGACY_INTERLEAVED_Q4K_BIN));
    assert!(Part::Ffn.matches("up_weights.bin"));
    assert!(Part::Ffn.matches(DOWN_FEATURES_BIN));
    // Gate vectors are their own part even though they share the FFN role.
    assert!(!Part::Ffn.matches(GATE_VECTORS_BIN));
}

#[test]
fn preset_client_is_attention_tier() {
    let parts = preset_parts("client").unwrap();
    assert!(parts.contains(&Part::Attn));
    assert!(parts.contains(&Part::Norms));
    assert!(parts.contains(&Part::Embed));
    assert!(parts.contains(&Part::Tokenizer));
    // Client slice must NOT carry FFN compute weights — defeats the point.
    assert!(!parts.contains(&Part::Ffn));
}

#[test]
fn preset_server_carries_ffn_not_attention() {
    let parts = preset_parts("server").unwrap();
    assert!(parts.contains(&Part::Ffn));
    assert!(parts.contains(&Part::Gate));
    assert!(parts.contains(&Part::DownMeta));
    // FFN-service server runs no attention → skip attn weights.
    assert!(!parts.contains(&Part::Attn));
    // …but it still needs embed + norms: `load_model_weights_kquant`
    // unconditionally reads embeddings.bin and pulls norms from the
    // weight manifest. Omitting them crashes the server on startup
    // with "No such file or directory".
    assert!(parts.contains(&Part::Embed));
    assert!(parts.contains(&Part::Norms));
}

#[test]
fn preset_unknown_errors() {
    assert!(preset_parts("xyz").is_err());
}

#[test]
fn preset_attn_is_attention_without_embed() {
    // 3-tier client — attn + norms only. Embedding table is
    // delegated to an embed server per ADR-0008, so we specifically
    // must NOT include Part::Embed. Size win on 4B is ~2.7 GB.
    let parts = preset_parts("attn").unwrap();
    assert!(parts.contains(&Part::Attn));
    assert!(parts.contains(&Part::Norms));
    assert!(!parts.contains(&Part::Embed), "attn preset must drop embed");
    assert!(!parts.contains(&Part::Gate));
    assert!(!parts.contains(&Part::Ffn));
    assert!(
        !parts.contains(&Part::Tokenizer),
        "tokenizer lives with embed server"
    );
}

#[test]
fn preset_attn_alias_attention() {
    // `attention` is a spelling alias for `attn` — same part set.
    let a = preset_parts("attn").unwrap();
    let b = preset_parts("attention").unwrap();
    assert_eq!(a, b);
}

#[test]
fn preset_embed_carries_embed_and_tokenizer_only() {
    // Embed-server slice. The server from ADR-0008 needs the
    // embedding table + tokenizer; it doesn't run any compute so
    // attention, gate, and FFN all stay out.
    let parts = preset_parts("embed").unwrap();
    assert!(parts.contains(&Part::Embed));
    assert!(parts.contains(&Part::Tokenizer));
    assert!(!parts.contains(&Part::Attn));
    assert!(!parts.contains(&Part::Gate));
    assert!(!parts.contains(&Part::Ffn));
    assert!(
        !parts.contains(&Part::Norms),
        "embed server doesn't run attention — no norms"
    );
}

#[test]
fn preset_embed_alias_embed_server() {
    let a = preset_parts("embed").unwrap();
    let b = preset_parts("embed-server").unwrap();
    assert_eq!(a, b);
}

#[test]
fn attn_plus_embed_equals_client_minus_manifests() {
    // Sanity: an `attn` slice + an `embed` slice cover the same
    // runtime bytes as the 2-tier `client` preset (modulo label
    // bookkeeping). Concatenating the two shouldn't miss any
    // deployment-critical part.
    let client = preset_parts("client").unwrap();
    let attn = preset_parts("attn").unwrap();
    let embed = preset_parts("embed").unwrap();
    let union: BTreeSet<Part> = attn.union(&embed).copied().collect();
    // Client includes: Attn, Norms, Embed, Tokenizer, Manifest, Labels.
    // attn ∪ embed includes: Attn, Norms, Manifest, Labels (attn) + Embed, Tokenizer, Labels (embed).
    // Both cover Attn+Norms+Embed+Tokenizer — the actual runtime bytes.
    for critical in [Part::Attn, Part::Norms, Part::Embed, Part::Tokenizer] {
        assert!(
            union.contains(&critical),
            "attn ∪ embed missing {critical:?}, which client has"
        );
        assert!(client.contains(&critical));
    }
}

#[test]
fn effective_level_client_is_attention() {
    let parts: BTreeSet<Part> = [Part::Attn, Part::Norms, Part::Embed, Part::Tokenizer]
        .into_iter()
        .collect();
    let lvl = effective_level(&parts, larql_vindex::ExtractLevel::All);
    assert_eq!(lvl, larql_vindex::ExtractLevel::Attention);
}

#[test]
fn effective_level_server_is_browse_without_attn() {
    // Server preset omits attn → effective level caps at Browse, even with FFN.
    let parts: BTreeSet<Part> = [Part::Gate, Part::Ffn, Part::DownMeta, Part::Tokenizer]
        .into_iter()
        .collect();
    let lvl = effective_level(&parts, larql_vindex::ExtractLevel::All);
    assert_eq!(lvl, larql_vindex::ExtractLevel::Browse);
}

#[test]
fn effective_level_capped_by_source() {
    // Even a full parts set can't claim a higher tier than the source.
    let parts: BTreeSet<Part> = [
        Part::Attn,
        Part::Norms,
        Part::Embed,
        Part::Ffn,
        Part::Gate,
        Part::DownMeta,
        Part::LmHead,
        Part::Tokenizer,
    ]
    .into_iter()
    .collect();
    let lvl = effective_level(&parts, larql_vindex::ExtractLevel::Browse);
    assert_eq!(lvl, larql_vindex::ExtractLevel::Browse);
}

#[test]
fn a_slice_declares_only_the_files_it_carries() {
    // A checksum for a file left behind fails `larql verify` on an
    // intact slice.
    let tmp = tempfile::tempdir().unwrap();
    let src = tmp.path().join("src");
    std::fs::create_dir_all(&src).unwrap();
    let index = serde_json::json!({
        "version": 2, "model": "m", "family": "f", "num_layers": 1,
        "hidden_size": 4, "intermediate_size": 8, "vocab_size": 2,
        "embed_scale": 1.0, "layers": [], "down_top_k": 1,
        "checksums": {GATE_VECTORS_BIN: "g", EMBEDDINGS_BIN: "e"}
    });
    std::fs::write(src.join(INDEX_JSON), index.to_string()).unwrap();
    std::fs::write(src.join(GATE_VECTORS_BIN), b"g").unwrap();
    std::fs::write(src.join(EMBEDDINGS_BIN), b"e").unwrap();
    let dst = tmp.path().join("dst");
    let parts: BTreeSet<Part> = [Part::Embed].into_iter().collect();
    slice_vindex(&src, &dst, parts, false, false).unwrap();
    let sliced = larql_vindex::load_vindex_config(&dst).unwrap();
    let declared: Vec<String> = sliced.checksums.unwrap().into_keys().collect();
    assert_eq!(declared, [EMBEDDINGS_BIN]);
}
