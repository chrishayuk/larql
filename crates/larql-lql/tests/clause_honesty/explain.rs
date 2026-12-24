//! `EXPLAIN INFER`: what each clause changes, and what each binding refuses.

use larql_vindex::format::filenames::FEATURE_LABELS_JSON;

use crate::support::*;

/// The `L n: … gate=…` rows, as (layer, row).
fn feature_rows(out: &str) -> Vec<(usize, String)> {
    out.lines()
        .filter(|line| line.contains(" gate="))
        .map(|line| {
            let (layer, _) = line.trim_start()[1..].split_once(':').expect("a layer");
            (layer.trim().parse().unwrap(), line.to_string())
        })
        .collect()
}

/// The one-line-per-layer rows of `WITH ATTENTION`.
fn attention_rows(out: &str) -> Vec<&str> {
    out.lines()
        .filter(|line| line.starts_with("  L") && !line.contains(" gate="))
        .collect()
}

#[test]
fn a_band_keeps_its_layers_and_names_itself() {
    let dir = v2_vindex();
    declare_bands(dir.path());
    let mut session = bound(dir.path());
    seed(&mut session);
    for (band, label, layer) in [
        ("SYNTAX", "(syntax)", 0),
        ("KNOWLEDGE", "(knowledge)", 1),
        ("OUTPUT", "(output)", 1),
    ] {
        let out = run(
            &mut session,
            &format!(r#"EXPLAIN INFER "[1]" {band} TOP 1000;"#),
        );
        assert!(out.contains(label), "{out}");
        let rows = feature_rows(&out);
        assert!(!rows.is_empty(), "{out}");
        assert!(rows.iter().all(|(l, _)| *l == layer), "{band}: {out}");
    }
}

#[test]
fn verbose_with_attention_lists_the_features_under_the_attention_line() {
    let dir = v2_vindex();
    let mut session = bound(dir.path());
    seed(&mut session);
    let compact = run(&mut session, r#"EXPLAIN INFER "[1]" WITH ATTENTION;"#);
    assert_eq!(attention_rows(&compact).len(), 2, "{compact}");
    assert!(feature_rows(&compact).is_empty(), "{compact}");

    let verbose = run(
        &mut session,
        r#"EXPLAIN INFER "[1]" VERBOSE WITH ATTENTION;"#,
    );
    assert_eq!(
        attention_rows(&verbose),
        attention_rows(&compact),
        "{verbose}"
    );
    let listed = feature_rows(&verbose);
    assert!(!listed.is_empty(), "{verbose}");
    let plain = run(&mut session, r#"EXPLAIN INFER "[1]" VERBOSE;"#);
    assert_eq!(listed, feature_rows(&plain), "{verbose}");
}

#[test]
fn relations_only_ranks_the_gates_that_fired_first() {
    let dir = v2_vindex();
    let labels: serde_json::Map<String, serde_json::Value> = (0..2)
        .flat_map(|layer| (0..32).map(move |f| (format!("L{layer}_F{f}"), "capital".into())))
        .collect();
    std::fs::write(
        dir.path().join(FEATURE_LABELS_JSON),
        serde_json::Value::Object(labels).to_string(),
    )
    .unwrap();
    let mut session = bound(dir.path());
    seed(&mut session);
    let out = run(
        &mut session,
        r#"EXPLAIN INFER "[1]" RELATIONS ONLY TOP 1000;"#,
    );
    let rows = feature_rows(&out);
    assert!(!rows.is_empty(), "{out}");
    assert!(rows.iter().all(|(_, row)| row.contains("capital")), "{out}");
    let gates = |layer: usize| -> Vec<f32> {
        rows.iter()
            .filter(|(l, _)| *l == layer)
            .map(|(_, row)| {
                let (_, rest) = row.split_once("gate=").unwrap();
                rest.split_whitespace().next().unwrap().parse().unwrap()
            })
            .collect()
    };
    for layer in 0..2 {
        // Largest first among the positive gates, then among the others.
        let shown = gates(layer);
        let mut ranked = shown.clone();
        ranked.sort_by(|a, b| {
            (b.is_sign_positive(), b.abs())
                .partial_cmp(&(a.is_sign_positive(), a.abs()))
                .unwrap()
        });
        assert_eq!(shown, ranked, "layer {layer}: {out}");
    }

    let compact = run(
        &mut session,
        r#"EXPLAIN INFER "[1]" RELATIONS ONLY WITH ATTENTION;"#,
    );
    let attention = attention_rows(&compact);
    assert_eq!(attention.len(), 2, "{compact}");
    assert!(
        attention.iter().all(|row| row.contains("capital")),
        "{compact}"
    );
}

#[test]
fn an_override_is_reported_beside_the_models_own_answer() {
    let dir = v2_vindex();
    let mut session = bound(dir.path());
    let prompt = insert_knn(&mut session, ["[1]", "capital", "[7]"]);
    for clause in ["", "WITH ATTENTION"] {
        let out = run(
            &mut session,
            &format!(r#"EXPLAIN INFER "{prompt}" {clause};"#),
        );
        let prediction = out.lines().nth(1).unwrap();
        assert!(prediction.starts_with("Prediction: [7] ("), "{out}");
        assert!(prediction.contains("model_top1="), "{out}");
        assert!(
            out.contains("not part of the residual/FFN trace until materialized"),
            "{out}"
        );
    }
}

#[test]
fn a_vindex_that_cannot_run_it_refuses() {
    let dir = v2_vindex();
    declare_no_weights(dir.path());
    let err = refused(&mut bound(dir.path()), r#"EXPLAIN INFER "[1]";"#);
    assert!(err.contains("requires model weights"), "{err}");

    let quantised = q4k_vindex();
    let mut session = bound(quantised.path());
    let err = refused(&mut session, r#"EXPLAIN INFER "[1]" WITH ATTENTION;"#);
    assert!(err.contains("Omit WITH ATTENTION"), "{err}");
    // The advice in that refusal works.
    let out = run(&mut session, r#"EXPLAIN INFER "[1]";"#);
    assert!(out.contains("Prediction: "), "{out}");
}

#[test]
fn live_weights_answer_without_a_trace_and_refuse_its_filters() {
    let (mut session, _checkpoint) = weight_session();
    let out = run(&mut session, r#"EXPLAIN INFER "[3]";"#);
    assert!(out.contains("(dense — no vindex)"), "{out}");
    assert!(
        out.contains("no per-feature trace without a vindex"),
        "{out}"
    );
    assert!(feature_rows(&out).is_empty(), "{out}");
    for (clause, named) in [
        ("LAYERS 0-1", "LAYERS"),
        ("SYNTAX", "a layer band"),
        ("VERBOSE", "VERBOSE"),
        ("RELATIONS ONLY", "RELATIONS ONLY"),
        ("WITH ATTENTION", "WITH ATTENTION"),
    ] {
        let err = refused(&mut session, &format!(r#"EXPLAIN INFER "[3]" {clause};"#));
        assert!(
            err.contains(&format!("EXPLAIN INFER: {named} not supported on live")),
            "{err}"
        );
    }
}
