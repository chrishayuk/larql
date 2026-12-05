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
