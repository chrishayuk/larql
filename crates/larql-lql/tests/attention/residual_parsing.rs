//! `COMPARE RESIDUAL`, `PREVIOUS TOKEN`, `CAPTURE HEAD OUTPUT` and the `OUTPUT` / `ZERO` edits parse into the
//! statement they name, and every wrong word says what would have been accepted.

use larql_lql::ast::{
    CarrierSite, Edit, HeadRef, LayerSelection, OutputEdit, Prompt, ResidualEdit, ResidualSite,
    RowEdit, RowKind, ZeroEdit,
};
use larql_lql::{parse, Statement};

fn parsed(source: &str) -> Statement {
    parse(source).unwrap_or_else(|e| panic!("{source}: {e}"))
}

fn error(source: &str) -> String {
    match parse(source) {
        Ok(statement) => panic!("{source} parsed as {statement:?}"),
        Err(e) => e.to_string(),
    }
}

fn head(layer: usize, head: usize) -> HeadRef {
    HeadRef { layer, head }
}

#[test]
fn compare_residual_takes_two_prompts_positions_layers_and_sites() {
    match parsed(
        "COMPARE RESIDUAL named, called AT POSITIONS (4, 3) LAYERS (0, 4) \
         SITES (embedding, attention.write, ffn.write, post_attention, residual);",
    ) {
        Statement::CompareResidual {
            a,
            b,
            positions,
            layers,
            sites,
            heads,
        } => {
            assert!(heads.is_empty());
            assert_eq!(a, Prompt::Named("named".into()));
            assert_eq!(b, Prompt::Named("called".into()));
            assert_eq!(positions, Some((4, 3)));
            assert_eq!(layers, LayerSelection::List(vec![0, 4]));
            assert_eq!(
                sites,
                [
                    ResidualSite::Embedding,
                    ResidualSite::AttentionWrite,
                    ResidualSite::FfnWrite,
                    ResidualSite::PostAttention,
                    ResidualSite::Residual,
                ]
            );
        }
        other => panic!("{other:?}"),
    }
    match parsed("compare residual \"a b\", TOKENS (1, 2) at position 1 layers all;") {
        Statement::CompareResidual {
            a,
            b,
            positions,
            layers,
            sites,
            heads,
        } => {
            assert!(heads.is_empty());
            assert_eq!(a, Prompt::Text("a b".into()));
            assert_eq!(b, Prompt::Tokens(vec![1, 2]));
            assert_eq!(positions, Some((1, 1)));
            assert_eq!(layers, LayerSelection::All);
            assert!(sites.is_empty());
        }
        other => panic!("{other:?}"),
    }
    match parsed("COMPARE RESIDUAL a, b") {
        Statement::CompareResidual {
            positions, layers, ..
        } => {
            assert_eq!(positions, None);
            assert_eq!(layers, LayerSelection::All);
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn previous_token_takes_a_position_and_a_top() {
    match parsed("PREVIOUS TOKEN named AT POSITION 4 TOP 5;") {
        Statement::PreviousToken {
            prompt,
            position,
            top,
        } => {
            assert_eq!(prompt, Prompt::Named("named".into()));
            assert_eq!(position, Some(4));
            assert_eq!(top, Some(5));
        }
        other => panic!("{other:?}"),
    }
    match parsed("previous token TOKENS (1, 2, 3)") {
        Statement::PreviousToken { position, top, .. } => {
            assert_eq!((position, top), (None, None));
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn capture_head_output_keeps_heads_at_positions_by_name() {
    match parsed("CAPTURE HEAD OUTPUT FROM called AT POSITION 4 HEADS (L4H11, L2H2) AS prev;") {
        Statement::CaptureHeadOutput {
            prompt,
            positions,
            heads,
            name,
        } => {
            assert_eq!(prompt, Prompt::Named("called".into()));
            assert_eq!(positions, vec![4]);
            assert_eq!(heads, vec![head(4, 11), head(2, 2)]);
            assert_eq!(name, "prev");
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn with_takes_output_and_zero_beside_cached_rows() {
    match parsed(
        "INFER named PROBE (\" Lily\") WITH ZERO HEAD L4H11 AT POSITION 4, \
         OUTPUT prev HEAD L4H11 AT POSITIONS (5, 6), ZERO HEADS (L2H2, L3H7), VALUES v;",
    ) {
        Statement::Infer { analysis, .. } => assert_eq!(
            analysis.edits,
            vec![
                Edit::Zero(ZeroEdit {
                    heads: vec![head(4, 11)],
                    positions: vec![4],
                }),
                Edit::Output(OutputEdit {
                    capture: "prev".into(),
                    heads: vec![head(4, 11)],
                    positions: vec![5, 6],
                }),
                Edit::Zero(ZeroEdit {
                    heads: vec![head(2, 2), head(3, 7)],
                    positions: vec![],
                }),
                Edit::Rows(RowEdit {
                    kind: RowKind::Values,
                    capture: "v".into(),
                    heads: vec![],
                    positions: vec![],
                }),
            ]
        ),
        other => panic!("{other:?}"),
    }
    match parsed("ATTENTION named HEAD L5H5 WITH OUTPUT prev;") {
        Statement::Attention { edits, .. } => assert_eq!(
            edits,
            vec![Edit::Output(OutputEdit {
                capture: "prev".into(),
                heads: vec![],
                positions: vec![],
            })]
        ),
        other => panic!("{other:?}"),
    }
}

#[test]
fn capture_residual_keeps_a_site_at_positions_and_layers_by_name() {
    for (source, site, positions, layers) in [
        (
            "CAPTURE RESIDUAL FROM called AT POSITION 4 LAYERS (0, 2) AS r;",
            CarrierSite::Residual,
            vec![4],
            vec![0, 2],
        ),
        (
            "capture post_attention from called layer 3 at positions (1, 2) as r",
            CarrierSite::PostAttention,
            vec![1, 2],
            vec![3],
        ),
    ] {
        match parsed(source) {
            Statement::CaptureResidual {
                site: s,
                prompt,
                positions: p,
                layers: l,
                name,
            } => {
                assert_eq!(s, site);
                assert_eq!(prompt, Prompt::Named("called".into()));
                assert_eq!((p, l), (positions, layers));
                assert_eq!(name, "r");
            }
            other => panic!("{other:?}"),
        }
    }
    match parsed("INFER named WITH RESIDUAL r LAYERS (1, 2) AT POSITION 5, RESIDUAL q;") {
        Statement::Infer { analysis, .. } => assert_eq!(
            analysis.edits,
            vec![
                Edit::Residual(ResidualEdit {
                    capture: "r".into(),
                    layers: vec![1, 2],
                    positions: vec![5],
                }),
                Edit::Residual(ResidualEdit {
                    capture: "q".into(),
                    layers: vec![],
                    positions: vec![],
                }),
            ]
        ),
        other => panic!("{other:?}"),
    }
    // The file form still parses as before.
    assert!(matches!(
        parsed("CAPTURE residual AT LAYER 1 FOR \"x\" TO \"r.npy\";"),
        Statement::Capture { .. }
    ));
}

#[test]
fn watch_takes_several_heads_and_a_source() {
    match parsed("INFER a WATCH (L5H5, L7H2) SOURCE 4 TOP 2;") {
        Statement::Infer { analysis, .. } => {
            let watch = analysis.watch.unwrap();
            assert_eq!(watch.heads, vec![head(5, 5), head(7, 2)]);
            assert_eq!((watch.top, watch.source), (Some(2), Some(4)));
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn each_statement_names_its_verb() {
    for (source, verb) in [
        ("COMPARE RESIDUAL a, b;", "COMPARE RESIDUAL"),
        ("PREVIOUS TOKEN a;", "PREVIOUS TOKEN"),
        (
            "CAPTURE RESIDUAL FROM a AT POSITION 1 LAYER 0 AS r;",
            "CAPTURE RESIDUAL",
        ),
        (
            "CAPTURE HEAD OUTPUT FROM a AT POSITION 1 HEAD L0H0 AS h;",
            "CAPTURE HEAD OUTPUT",
        ),
    ] {
        assert_eq!(parsed(source).verb(), verb);
    }
}

#[test]
fn a_wrong_word_says_what_would_have_been_accepted() {
    for (source, says) in [
        ("COMPARE a, b;", "after COMPARE expected RESIDUAL"),
        ("COMPARE RESIDUAL a b;", "expected , <b>"),
        (
            "COMPARE RESIDUAL a, b SITES (bogus);",
            "SITES expected a site",
        ),
        (
            "COMPARE RESIDUAL a, b SITES (attention.read);",
            "got attention.read",
        ),
        (
            "COMPARE RESIDUAL a, b SITES (ffn.);",
            "SITES expected a site",
        ),
        (
            "COMPARE RESIDUAL a, b AT POSITIONS (1, 2, 3);",
            "one position in each prompt",
        ),
        ("PREVIOUS a;", "after PREVIOUS expected TOKEN"),
        (
            "PREVIOUS TOKEN a AT POSITIONS (1, 2);",
            "reads one position",
        ),
        ("CAPTURE HEAD a;", "after CAPTURE HEAD expected OUTPUT"),
        (
            "CAPTURE HEAD OUTPUT a AT POSITION 1 HEAD L0H0 AS h;",
            "after CAPTURE HEAD OUTPUT expected FROM",
        ),
        (
            "INFER a WITH ZERO AT POSITION 4;",
            "after ZERO expected HEAD or HEADS",
        ),
        ("INFER a WITH OUTPUT;", "after OUTPUT expected a name"),
        ("INFER a WITH RESIDUAL;", "after RESIDUAL expected a name"),
        (
            "CAPTURE RESIDUAL FROM a AT POSITION 1 AS r;",
            "expected AT POSITION, LAYER or LAYERS",
        ),
        (
            "CAPTURE RESIDUAL FROM a AT POSITION 1 LAYER 0 r;",
            "after CAPTURE residual ... LAYERS expected AS",
        ),
        (
            "CAPTURE ffn.input FROM a AT POSITION 1 LAYER 0 AS r;",
            "its site is residual or post_attention",
        ),
    ] {
        let message = error(source);
        assert!(message.contains(says), "{source}: {message}");
    }
}

#[test]
fn compare_residual_reads_head_writes_for_chosen_heads() {
    match parsed("COMPARE RESIDUAL a, b SITES (attention.head_write) HEADS (L4H11, L2H2);") {
        Statement::CompareResidual { sites, heads, .. } => {
            assert_eq!(sites, [ResidualSite::AttentionHeadWrite]);
            assert_eq!(heads.len(), 2);
            assert_eq!((heads[0].layer, heads[0].head), (4, 11));
        }
        other => panic!("{other:?}"),
    }
    assert!(parse("COMPARE RESIDUAL a, b HEAD L1H1;")
        .unwrap_err()
        .to_string()
        .contains("add it to SITES"));
}

#[test]
fn lens_takes_a_prompt_a_position_layers_probes_and_top() {
    match parsed("LENS named AT POSITION 4 LAYERS (0, 5) PROBE (\" Lily\", \" Mary\") TOP 3;") {
        Statement::Lens {
            prompt,
            position,
            layers,
            probes,
            top,
        } => {
            assert_eq!(prompt, Prompt::Named("named".into()));
            assert_eq!(position, Some(4));
            assert_eq!(layers, LayerSelection::List(vec![0, 5]));
            assert_eq!(probes, [" Lily", " Mary"]);
            assert_eq!(top, Some(3));
        }
        other => panic!("{other:?}"),
    }
    match parsed("lens \"a b\" layers all") {
        Statement::Lens {
            position,
            layers,
            probes,
            top,
            ..
        } => {
            assert_eq!(
                (position, layers, probes.len(), top),
                (None, LayerSelection::All, 0, None)
            );
        }
        other => panic!("{other:?}"),
    }
    assert!(parse("LENS named AT POSITIONS (1, 2);")
        .unwrap_err()
        .to_string()
        .contains("reads one position"));
    assert_eq!(parsed("LENS x;").verb(), "LENS");
}
