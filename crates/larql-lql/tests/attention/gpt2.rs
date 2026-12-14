//! The GPT-2 investigation the attention statements were made for, pinned against `larql vindex3 observe` and
//! the scripts that read its records, whose numbers these are. Ignored by default:
//!
//! ```sh
//! LARQL_GPT2_CONTAINER=<path to the larql/gpt2 container> \
//!   cargo test --release -p larql-lql --test attention gpt2 -- --ignored --nocapture
//! ```

use larql_lql::Session;

use crate::support::*;

const CONTAINER_VAR: &str = "LARQL_GPT2_CONTAINER";

/// BOS, 50 random GPT-2 tokens, then the same 50 again.
const REPEAT: &str = "50256,30390,4251,32095,17649,47168,12843,38658,42732,10107,27207,13314,43691,10570,36026,\
44111,41435,47764,23061,23532,35254,28756,3032,14526,48979,1859,40603,42664,39883,47000,30017,13701,5408,47156,\
3185,15768,48882,32604,46518,8407,39172,49235,15366,35770,9036,19522,30710,28418,4459,23225,34566,30390,4251,\
32095,17649,47168,12843,38658,42732,10107,27207,13314,43691,10570,36026,44111,41435,47764,23061,23532,35254,\
28756,3032,14526,48979,1859,40603,42664,39883,47000,30017,13701,5408,47156,3185,15768,48882,32604,46518,8407,\
39172,49235,15366,35770,9036,19522,30710,28418,4459,23225,34566";

/// The list, with " snake" at position 5.
const SNAKE: &str =
    "<|endoftext|> honey tiger milk silver snake glass rice mango honey tiger milk silver";
/// " red" where " snake" was.
const RED: &str =
    "<|endoftext|> honey tiger milk silver red glass rice mango honey tiger milk silver";
/// " stone" before " snake", so its key no longer says "after silver".
const STONE: &str =
    "<|endoftext|> honey tiger milk stone snake glass rice mango honey tiger milk silver";
/// " silver" before " rice", so its key says "after silver".
const SILVER: &str =
    "<|endoftext|> honey tiger milk silver snake silver rice mango honey tiger milk silver";

const ASK: &str = "INFER snake PROBE (\" snake\", \" red\") WATCH L5H5 GENERATE 3";

fn session() -> Session {
    let container = std::env::var(CONTAINER_VAR)
        .unwrap_or_else(|_| panic!("set {CONTAINER_VAR} to the larql/gpt2 container"));
    let mut s = Session::new();
    run(&mut s, &format!("USE \"{}\";", q(container)));
    s
}

#[test]
#[ignore = "needs the larql/gpt2 container in LARQL_GPT2_CONTAINER"]
fn gpt2_predicts_the_repeat_and_five_heads_copy() {
    let mut s = session();
    let infer = run(
        &mut s,
        "INFER \" honey tiger milk silver snake glass rice mango honey tiger milk silver\" TOP 3;",
    );
    assert!(
        infer[1].contains("snake") && infer[1].contains("(91.38%)"),
        "{infer:?}"
    );

    run(&mut s, &format!("LET repeat = TOKENS ({REPEAT});"));
    let induction = run(&mut s, "INDUCTION repeat TOP 5;");
    println!("{}", induction.join("\n"));
    assert_eq!(induction[2], "  guessing at random    2.0e-05");
    assert_eq!(induction[3], "  first time through    1.5e-06");
    assert_eq!(induction[4], "  second time through   0.86");
    let heads: Vec<String> = induction[6..]
        .iter()
        .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
        .collect();
    assert_eq!(
        heads,
        [
            "L6H9 0.941",
            "L5H5 0.936",
            "L7H10 0.920",
            "L5H1 0.911",
            "L7H2 0.852"
        ]
    );
}

#[test]
#[ignore = "needs the larql/gpt2 container in LARQL_GPT2_CONTAINER"]
fn gpt2_reads_red_from_five_heads_and_finds_rice_with_two_keys() {
    let mut s = session();
    for (name, text) in [
        ("snake", SNAKE),
        ("red", RED),
        ("stone", STONE),
        ("silver", SILVER),
    ] {
        run(&mut s, &format!("LET {name} = \"{text}\";"));
    }
    run(
        &mut s,
        "CAPTURE VALUES FROM red AT POSITION 5 HEADS (L5H5, L5H1, L6H9, L7H10, L7H2) AS red_values;",
    );
    run(
        &mut s,
        "CAPTURE KEYS FROM stone AT POSITION 5 HEAD L5H5 AS stone_key;",
    );
    run(
        &mut s,
        "CAPTURE KEYS FROM silver AT POSITION 7 HEAD L5H5 AS silver_key;",
    );

    let looks_at_snake = "L5H5 from 12 \" silver\":  5 \" snake\" 0.688 | 0 \"<|endoftext|>\" 0.270 | 1 \" honey\" 0.028 | 7 \" rice\" 0.008";
    let base = run(&mut s, &format!("{ASK};"));
    let one = run(&mut s, &format!("{ASK} WITH VALUES red_values HEAD L5H5;"));
    let five = run(&mut s, &format!("{ASK} WITH VALUES red_values;"));
    let keys = run(
        &mut s,
        &format!("{ASK} WITH KEYS stone_key, KEYS silver_key;"),
    );
    for lines in [&base, &one, &five, &keys] {
        println!("{}\n", lines.join("\n"));
    }
    let tail = |lines: &[String]| -> Vec<String> {
        lines
            .iter()
            .filter(|l| !l.starts_with("with "))
            .cloned()
            .collect()
    };
    assert_eq!(
        tail(&base),
        [
            "p(\" snake\") 0.967   p(\" red\") 0.000",
            looks_at_snake,
            "generated: \" snake glass rice\"",
        ]
    );
    assert_eq!(
        tail(&one),
        [
            "p(\" snake\") 0.964   p(\" red\") 0.000",
            looks_at_snake,
            "cache-row interventions: 1 declared, 1 fired",
            "generated: \" snake glass rice\"",
        ]
    );
    assert_eq!(
        tail(&five),
        [
            "p(\" snake\") 0.018   p(\" red\") 0.214",
            looks_at_snake,
            "cache-row interventions: 5 declared, 5 fired",
            "generated: \" red wine white\"",
        ]
    );
    assert_eq!(
        tail(&keys),
        [
            "p(\" snake\") 0.965   p(\" red\") 0.000",
            "L5H5 from 12 \" silver\":  7 \" rice\" 0.823 | 0 \"<|endoftext|>\" 0.155 | 1 \" honey\" 0.016 | 5 \" snake\" 0.002",
            "cache-row interventions: 2 declared, 2 fired",
            "generated: \" snake glass rice\"",
        ]
    );
}

/// Lily after "named", and after "called": one token different, Lily at position 4 in both.
const NAMED: &str =
    "<|endoftext|> The girl named Lily had a red ball, and every day the girl named";
const CALLED: &str =
    "<|endoftext|> The girl called Lily had a red ball, and every day the girl named";
/// The SHA-256 of L4H11's `ctx_h` at Lily in CALLED, as `vindex3 observe --capture-heads 4:11:4` writes it.
const CALLED_L4H11_SHA256: &str =
    "d12524a5379f92a7656db7d424b3947631b856d9ed8b3e2b3fca0b264bbd9f88";

/// The numbers below are `larql vindex3 observe`'s, on the same prompts:
/// `--capture 0:attention:4,0:ffn:4,4:attention:4,4:ffn:4` (the COMPARE rows, recomputed from the two capture
/// files), `--capture-heads 4:11:4` (the hash), and `--intervene` with a `head` entry of kind `zero`, then
/// `replace` from that capture file, with `--heads --logprobs-out` (p(" Lily") 0.686787 and 0.675617; L5H5's
/// sources from the `head_write` records).
#[test]
#[ignore = "needs the larql/gpt2 container in LARQL_GPT2_CONTAINER"]
fn gpt2_lily_compare_previous_token_and_head_output_match_observe() {
    let mut s = session();
    run(&mut s, &format!("LET named = \"{NAMED}\";"));
    run(&mut s, &format!("LET called = \"{CALLED}\";"));

    let previous = run(&mut s, "PREVIOUS TOKEN named AT POSITION 4 TOP 3;");
    assert_eq!(
        previous,
        [
            "named: 16 tokens; attention from 4 \" Lily\" to 3 \" named\", top 3 of 144 heads:",
            "  L4H11  1.000",
            "  L2H2   0.789",
            "  L2H8   0.743",
        ]
    );

    let compare = run(
        &mut s,
        "COMPARE RESIDUAL named, called AT POSITION 4 LAYERS (0, 4) SITES (post_attention, residual);",
    );
    let rows: Vec<String> = compare[2..]
        .iter()
        .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
        .collect();
    assert_eq!(
        rows,
        [
            "0 post_attention 0.9982 36.357 35.399 2.358",
            "0 residual 0.9985 65.362 65.863 3.602",
            "4 post_attention 0.9901 83.775 82.248 11.754",
            "4 residual 0.9897 87.040 84.575 12.573",
        ]
    );

    run(
        &mut s,
        "CAPTURE HEAD OUTPUT FROM called AT POSITION 4 HEAD L4H11 AS called_prev;",
    );
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("called_prev.json");
    run(
        &mut s,
        &format!("EXPORT CAPTURE called_prev TO \"{}\";", q(&out)),
    );
    let file: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
    assert_eq!(file["captures"][0]["sha256"], CALLED_L4H11_SHA256);

    let ask = "INFER named PROBE (\" Lily\") WATCH L5H5";
    let zero = run(
        &mut s,
        &format!("{ask} WITH ZERO HEAD L4H11 AT POSITION 4;"),
    );
    let output = run(&mut s, &format!("{ask} WITH OUTPUT called_prev;"));
    for lines in [&zero, &output] {
        println!("{}\n", lines.join("\n"));
    }
    assert_eq!(
        zero[1..3],
        [
            "p(\" Lily\") 0.687",
            "L5H5 from 15 \" named\":  4 \" Lily\" 0.640 | 0 \"<|endoftext|>\" 0.315 | 5 \" had\" 0.023 | 2 \" girl\" 0.004",
        ]
    );
    assert_eq!(
        output[1..3],
        [
            "p(\" Lily\") 0.676",
            "L5H5 from 15 \" named\":  4 \" Lily\" 0.687 | 0 \"<|endoftext|>\" 0.275 | 5 \" had\" 0.020 | 2 \" girl\" 0.004",
        ]
    );
}

/// The SHA-256 of the residual leaving layer 4 at Lily in CALLED, as `vindex3 observe --capture 4:ffn:4` writes it.
const CALLED_L4_RESIDUAL_SHA256: &str =
    "217a48e75e3c3deee0558a58d20beed1c90fb7519c750f8f16751889c81dcca3";

/// The layer-4 numbers are `larql vindex3 observe`'s, run with `--intervene` and a `site: "ffn"` `replace`
/// entry that reads this statement's exported capture file: p(" Lily") 0.635616, L5H5's sources from the
/// `head_write` records. Layers 6 and 8 come after L5H5 has read Lily, so it does not move.
#[test]
#[ignore = "needs the larql/gpt2 container in LARQL_GPT2_CONTAINER"]
fn gpt2_lily_residual_sweep_matches_observe() {
    let mut s = session();
    run(&mut s, &format!("LET named = \"{NAMED}\";"));
    run(&mut s, &format!("LET called = \"{CALLED}\";"));
    run(
        &mut s,
        "CAPTURE RESIDUAL FROM called AT POSITION 4 LAYERS (4, 6, 8) AS called_lily;",
    );
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("called_lily.json");
    run(
        &mut s,
        &format!("EXPORT CAPTURE called_lily TO \"{}\";", q(&out)),
    );
    let file: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
    assert_eq!(file["captures"][0]["sha256"], CALLED_L4_RESIDUAL_SHA256);

    let sweep = run(
        &mut s,
        "INFER named PROBE (\" Lily\") WATCH L5H5 WITH RESIDUAL called_lily;",
    );
    println!("{}", sweep.join("\n"));
    let untouched = "  L5H5 from 15 \" named\":  4 \" Lily\" 0.775 | 0 \"<|endoftext|>\" 0.197 | 5 \" had\" 0.015 | 2 \" girl\" 0.003";
    assert_eq!(
        sweep,
        [
            "sweep: one run per layer, the residual replaced at layer 4, 6, 8",
            "layer 4:",
            "  with residual called_lily: residual L4@4",
            "  p(\" Lily\") 0.636",
            "  L5H5 from 15 \" named\":  4 \" Lily\" 0.527 | 0 \"<|endoftext|>\" 0.414 | 5 \" had\" 0.031 | 2 \" girl\" 0.006",
            "  residual interventions: 1 declared, 1 fired",
            "layer 6:",
            "  with residual called_lily: residual L6@4",
            "  p(\" Lily\") 0.733",
            untouched,
            "  residual interventions: 1 declared, 1 fired",
            "layer 8:",
            "  with residual called_lily: residual L8@4",
            "  p(\" Lily\") 0.733",
            untouched,
            "  residual interventions: 1 declared, 1 fired",
        ]
    );
}

/// `larql vindex3 observe --tokens <NAMED> --lens-tokens 20037 --lens-layers 0,5,11 --heads`: its `readout`
/// records at Lily (position 4) and at the last position, and its `head_write` / `head_sum` records at Lily in
/// layer 4. `LENS` and `attention.head_write` must give the same f64s, bit for bit.
const OBSERVE_LENS: [(usize, usize, f64, u64); 6] = [
    (4, 0, -0.11026938924927165, 1),
    (4, 5, -4.984849502988428, 22),
    (4, 11, -7.97058879270304, 300),
    (15, 0, -17.967637866042658, 5650),
    (15, 5, -11.73278708704938, 929),
    (15, 11, -0.3553069239273725, 1),
];
const OBSERVE_L4_HEAD_NORMS: [(usize, f64); 2] = [(5, 7.582864833333796), (11, 8.782893636739246)];
const OBSERVE_L4_HEAD_SUM_RESIDUAL: f64 = 1.7469403196068478e-07;

#[test]
#[ignore = "needs the larql/gpt2 container in LARQL_GPT2_CONTAINER"]
fn gpt2_lily_lens_and_head_writes_match_observe() {
    let mut s = session();
    run(&mut s, &format!("LET named = \"{NAMED}\";"));
    run(&mut s, &format!("LET called = \"{CALLED}\";"));
    let record = |s: &mut Session, stmt: &str| -> serde_json::Value {
        let outcome = larql_lql::run_batch_json_in(s, stmt);
        let r: serde_json::Value = serde_json::from_str(&outcome.lines[0]).unwrap();
        assert_eq!(r["ok"], true, "{r}");
        r["data"].clone()
    };
    for (position, layer, logprob, rank) in OBSERVE_LENS {
        let lens = record(
            &mut s,
            &format!("LENS named AT POSITION {position} LAYERS ({layer}) PROBE (\" Lily\");"),
        );
        let row = &lens["rows"][0];
        assert_eq!(row["layer"], layer);
        assert_eq!(
            row["probes"][0]["logprob"].as_f64().unwrap().to_bits(),
            logprob.to_bits()
        );
        assert_eq!(row["probes"][0]["rank"], rank);
    }
    let infer = record(&mut s, "INFER named PROBE (\" Lily\");");
    let last = OBSERVE_LENS[5].2;
    assert_eq!(
        infer["runs"][0]["probes"][0]["logprob"]
            .as_f64()
            .unwrap()
            .to_bits(),
        last.to_bits()
    );

    let heads = record(
        &mut s,
        "COMPARE RESIDUAL named, called AT POSITION 4 LAYERS (4) SITES (attention.head_write) \
         HEADS (L4H5, L4H11);",
    );
    for (row, (head, norm)) in heads["rows"]
        .as_array()
        .unwrap()
        .iter()
        .zip(OBSERVE_L4_HEAD_NORMS)
    {
        assert_eq!(row["head"], head);
        assert_eq!(row["norm_a"].as_f64().unwrap().to_bits(), norm.to_bits());
    }
    let law = heads["head_sum_residual"][0]["a"].as_f64().unwrap();
    assert_eq!(law.to_bits(), OBSERVE_L4_HEAD_SUM_RESIDUAL.to_bits());
}

/// #907 on the real model: a compose INSERT on GPT-2's biased FFN is refused
/// before anything changes. The synthetic gate in `insert_ffn_bias_refusal.rs`
/// runs in CI; this one confirms the shipped container takes the same path.
#[test]
#[ignore = "needs the larql/gpt2 container in LARQL_GPT2_CONTAINER"]
fn gpt2_compose_insert_is_refused_for_its_ffn_biases() {
    let mut s = session();
    let before = s.state_fingerprint();
    let err = try_run(
        &mut s,
        r#"INSERT INTO EDGES (entity, relation, target) VALUES ("France", "capital", "Paris") MODE COMPOSE;"#,
    )
    .expect_err("an FFN with biases is refused");
    assert!(
        err.contains("INSERT cannot yet edit an FFN with biases") && err.contains("#907"),
        "{err}"
    );
    let changed = s.state_fingerprint().changed_since(&before);
    assert!(changed.is_empty(), "the refusal changed {changed:?}");
}
