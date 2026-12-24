//! The site statements on the two blocks that are not sequential pre-norm: GPT-1, whose norms act on the residual
//! stream itself, and GPT-NeoX, whose attention and FFN both read the residual that entered the layer. OPT and
//! BLOOM, sequential pre-norm blocks whose position is an offset table and ALiBi, run beside them.

use std::path::Path;

use larql_lql::{run_batch_json_in, Session};
use larql_vindex::format::vindex3::fixtures::encode_fixture_container;
use larql_vindex::format::vindex3::fixtures_bloom::miniature_bloom;
use larql_vindex::format::vindex3::fixtures_gpt_neox::miniature_gpt_neox;
use larql_vindex::format::vindex3::fixtures_gptj::miniature_gptj;
use larql_vindex::format::vindex3::fixtures_openai_gpt::miniature_openai_gpt;
use larql_vindex::format::vindex3::fixtures_opt::miniature_opt;
use serde_json::Value;

use crate::support::{q, run};

/// A one-token prompt: its mean over positions is its only position.
const ONE: &str = "TOKENS (5)";
const MANY: &str = "TOKENS (3, 17, 28, 5)";
const SITES: [&str; 4] = [
    "attention.input",
    "attention.write",
    "ffn.input",
    "ffn.write",
];

fn with_session(write: impl FnOnce(&Path), check: impl FnOnce(&mut Session)) {
    let (checkpoint, container) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    encode_fixture_container(write, checkpoint.path(), container.path(), "block-form");
    let mut session = Session::new();
    run(&mut session, &format!("USE \"{}\";", q(container.path())));
    check(&mut session);
}

fn gpt1(dir: &Path) {
    miniature_openai_gpt(dir);
}

fn opt(dir: &Path) {
    miniature_opt(dir);
}

fn bloom(dir: &Path) {
    miniature_bloom(dir);
}

fn gptj(dir: &Path) {
    miniature_gptj(dir);
}

fn neox(dir: &Path) {
    miniature_gpt_neox(dir);
}

/// The score of a run, and how many of its declared interventions fired.
fn score(s: &mut Session, prompt: &str, with: &str) -> Value {
    let outcome = run_batch_json_in(s, &format!("INFER {prompt} SCORE TARGETS (7){with};"));
    assert_eq!(outcome.exit_code(), 0, "{with}: {:?}", outcome.lines);
    let record: Value = serde_json::from_str(&outcome.lines[0]).unwrap();
    let run = &record["data"]["runs"][0];
    let counts = &run["interventions"]["residual"];
    assert_eq!(counts["declared"], counts["fired"], "{with}");
    run["score"].clone()
}

/// What `CAPTURE SITE` reads at each point is what the block reads or writes there: put back, it changes nothing.
#[test]
fn a_captured_site_put_back_is_the_run_itself_on_every_block() {
    for write in [gpt1 as fn(&Path), neox, opt, bloom, gptj] {
        with_session(write, |s| {
            let plain = score(s, ONE, "");
            for site in SITES {
                let name = site.replace('.', "_");
                run(
                    s,
                    &format!("CAPTURE SITE {site} LAYER 1 FROM ({ONE}) MEAN AS {name};"),
                );
                let with = format!(" WITH SITE {site} LAYER 1 USING {name}");
                assert_eq!(plain, score(s, ONE, &with), "{site}");
            }
        });
    }
}

/// A parallel block's FFN already reads its attention's input, so routing one to the other is no change; on a
/// block that runs them in turn it is.
#[test]
fn only_a_parallel_ffn_already_reads_the_attention_input() {
    let edit = " WITH SITE ffn.input LAYER 1 FROM attention.input LAYER 1";
    for parallel in [neox as fn(&Path), gptj] {
        with_session(parallel, |s| {
            assert_eq!(score(s, MANY, ""), score(s, MANY, edit))
        });
    }
    with_session(gpt1, |s| {
        assert_ne!(score(s, MANY, ""), score(s, MANY, edit))
    });
}

/// The lens names only what it reads through: GPT-1 has no final norm.
#[test]
fn the_lens_names_a_final_norm_only_where_the_program_has_one() {
    for (write, through) in [
        (gpt1 as fn(&Path), "(output head, "),
        (neox, "(final norm + output head, "),
    ] {
        with_session(write, |s| {
            let lines = run(s, &format!("LENS {MANY} TOP 1;"));
            assert!(lines[0].contains(through), "{lines:?}");
        });
    }
}
