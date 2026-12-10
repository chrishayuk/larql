//! Attention: name prompts, read where heads look, capture cached rows and swap them in.

use crate::help::entry::{GroupHelp, Need, StatementHelp};
use crate::help::topic::HelpGroup;

pub(super) static GROUP: GroupHelp = GroupHelp {
    name: "HEADS",
    aliases: &["INTERVENE", "INTERVENTIONS", "ATTENTION HEADS"],
    title: "Inspect attention heads and intervene",
    intro: &[
        "Name prompts once with LET, then read where heads look (ATTENTION), score every head on a",
        "repeated sequence (INDUCTION), keep the key or value rows heads cache (CAPTURE VALUES/KEYS ... AS),",
        "and run INFER or ATTENTION WITH those rows swapped in. A prompt is \"<text>\", TOKENS (<id>, ...)",
        "or a name. A head is L<layer>H<head>; in VALUES and KEYS it is the KV head whose cached row is",
        "read or replaced. These run the same decode steps as `larql vindex3 observe` and compute with",
        "pending stored-weight ops, or are refused, as INFER is.",
    ],
};

/// The prompt forms every page here takes.
pub(super) const PROMPT_FORMS: &str =
    "A prompt is \"<text>\" (encoded as INFER encodes it), TOKENS (<id>, ...) or a name LET bound.";

/// What a statement that runs the model needs; a TOKENS prompt runs without a tokenizer.
pub(super) const RUN_NEEDS: &[Need] = &[
    Need::Vindex3,
    Need::Other(
        "A tokenizer for a text prompt, PROBE and token text; a TOKENS prompt runs without one.",
    ),
];

pub(super) static LET: StatementHelp = StatementHelp {
    name: "LET",
    aliases: &["PROMPTS", "NAMES"],
    group: HelpGroup::Attention,
    syntax: &[
        "LET <name> = \"<text>\";",
        "LET <name> = TOKENS (<id>, ...);",
        "LET <name> = TOKENS FROM \"<file>\";",
    ],
    does: &[
        "Names a prompt for the statements that take one (INFER, ATTENTION, INDUCTION, CAPTURE VALUES).",
        "Text is encoded when it runs, as INFER encodes it, with no chat template. TOKENS FROM reads",
        "token ids separated by commas or whitespace from a file, once, now. LET again replaces the prompt.",
    ],
    examples: &[
        "LET france = \"The capital of France is\";",
        "LET repeat = TOKENS (1, 2, 3, 1, 2, 3);",
        "LET repeat = TOKENS FROM \"repeat.tokens\";",
    ],
    needs: &[Need::Nothing],
    effect: &[
        "Session state: the name lasts until the session ends, and a new USE keeps it. Nothing is written.",
    ],
    operands: &["TOKENS FROM: a text file of non-negative token ids separated by commas or whitespace."],
    refusals: &[
        "A name a capture already holds; a file that cannot be read, holds no ids, or holds a word that is not an id.",
    ],
    related: &["SHOW PROMPTS", "INFER", "ATTENTION", "INDUCTION"],
};

pub(super) static SHOW_PROMPTS: StatementHelp = StatementHelp {
    name: "SHOW PROMPTS",
    aliases: &[],
    group: HelpGroup::Attention,
    syntax: &["SHOW PROMPTS;"],
    does: &["Lists the prompts LET named: each name, its text or how many token ids it holds."],
    examples: &["SHOW PROMPTS;"],
    needs: &[Need::Nothing],
    effect: &["Read-only."],
    operands: &[],
    refusals: &[],
    related: &["LET", "SHOW CAPTURES"],
};

pub(super) static ATTENTION: StatementHelp = StatementHelp {
    name: "ATTENTION",
    aliases: &["WHERE HEADS LOOK"],
    group: HelpGroup::Attention,
    syntax: &[
        "ATTENTION <prompt> {HEAD <h> | HEADS (<h>, ...)} [AT POSITION <n>] [TOP <n>] [WITH <edit>, ...];",
    ],
    does: &[
        "Runs the prompt and prints, for each query head, the source positions it weights most from one",
        "position (default: the prompt's last), with the token at each and its attention weight: the",
        "softmax distribution the executor computed. TOP is how many sources (default 5). WITH runs it",
        "with cached rows replaced, or heads' outputs replaced or zeroed, as in INFER (HELP INFER;).",
        PROMPT_FORMS,
    ],
    examples: &[
        "ATTENTION TOKENS (1, 2, 3, 1, 2) HEAD L0H0;",
        "ATTENTION \"The capital of France is\" HEADS (L5H1, L5H5) TOP 3;",
        "ATTENTION snake HEAD L5H5 WITH KEYS stone_key, KEYS silver_key;",
    ],
    needs: RUN_NEEDS,
    effect: &["Read-only."],
    operands: &[],
    refusals: &[
        "A layer the program does not have, a layer that is not softmax attention, or a head it does not have.",
        "A position outside the prompt; a prompt name LET never bound.",
    ],
    related: &["INDUCTION", "INFER", "CAPTURE VALUES", "LET"],
};

pub(super) static INDUCTION: StatementHelp = StatementHelp {
    name: "INDUCTION",
    aliases: &["INDUCTION SCORE"],
    group: HelpGroup::Attention,
    syntax: &["INDUCTION <prompt> [TOP <n>];"],
    does: &[
        "For a prompt that ends in a block of P tokens written twice (the largest such P; a leading BOS is",
        "fine), prints the model's probability of the actual next token, as a geometric mean over",
        "positions, at random (1/vocabulary), the first time through and the second time through; then",
        "every softmax head's induction score, the mean weight from each token of the second copy (but",
        "the last) to the token that followed it the first time. TOP heads are listed (default 10).",
        PROMPT_FORMS,
    ],
    examples: &["INDUCTION TOKENS (1, 2, 3, 4, 1, 2, 3, 4) TOP 3;", "INDUCTION repeat TOP 5;"],
    needs: RUN_NEEDS,
    effect: &["Read-only."],
    operands: &[],
    refusals: &[
        "A prompt that does not end in a block written twice, or whose block is shorter than 2 tokens.",
        "A program with no softmax attention layer.",
    ],
    related: &["ATTENTION", "LET"],
};

pub(super) static CAPTURE_ROWS: StatementHelp = StatementHelp {
    name: "CAPTURE VALUES",
    aliases: &["CAPTURE KEYS"],
    group: HelpGroup::Attention,
    syntax: &[
        "CAPTURE {VALUES | KEYS} FROM <prompt> AT {POSITION <n> | POSITIONS (<n>, ...)} {HEAD <h> | HEADS (<h>, ...)} AS <name>;",
    ],
    does: &[
        "Runs the prompt and keeps, by name, the value (or key) row each KV head caches at each",
        "position: what a later query reads there (VALUES) or scores against (KEYS, after any k-norm",
        "and rotary encoding). Rows are taken before any intervention, as `vindex3 observe",
        "--capture-values/--capture-keys` takes them. INFER ... WITH and ATTENTION ... WITH use them;",
        "EXPORT CAPTURE writes them to a file.",
        PROMPT_FORMS,
    ],
    examples: &[
        "CAPTURE VALUES FROM TOKENS (1, 2, 3) AT POSITION 1 HEAD L0H0 AS first;",
        "CAPTURE VALUES FROM red AT POSITION 5 HEADS (L5H5, L5H1, L6H9) AS red_values;",
        "CAPTURE KEYS FROM stone AT POSITION 5 HEAD L5H5 AS stone_key;",
    ],
    needs: RUN_NEEDS,
    effect: &[
        "Session state: the capture lasts until the session ends or a USE binds another model. Nothing is written.",
    ],
    operands: &[],
    refusals: &[
        "A name a prompt already holds; a layer or KV head the program does not have; a position outside the prompt.",
    ],
    related: &["SHOW CAPTURES", "EXPORT CAPTURE", "IMPORT CAPTURE", "INFER"],
};

pub(super) static SHOW_CAPTURES: StatementHelp = StatementHelp {
    name: "SHOW CAPTURES",
    aliases: &[],
    group: HelpGroup::Attention,
    syntax: &["SHOW CAPTURES;"],
    does: &[
        "Lists the captures the session holds, cached rows and head outputs: name, kind, heads,",
        "positions and the run.",
    ],
    examples: &["SHOW CAPTURES;"],
    needs: &[Need::Nothing],
    effect: &["Read-only."],
    operands: &[],
    refusals: &[],
    related: &["CAPTURE VALUES", "SHOW PROMPTS"],
};

pub(super) static EXPORT_CAPTURE: StatementHelp = StatementHelp {
    name: "EXPORT CAPTURE",
    aliases: &[],
    group: HelpGroup::Attention,
    syntax: &["EXPORT CAPTURE <name> TO \"<file>.json\";"],
    does: &[
        "Writes a capture to the file `larql vindex3 observe` writes for its kind, so a declaration for",
        "`--intervene` can reference it: cached rows as --capture-values-out / --capture-keys-out write",
        "them (by file, layer, kv_head and position), head outputs as --capture-heads-out writes them",
        "(by file, layer, head and position).",
    ],
    examples: &["EXPORT CAPTURE red_values TO \"red.json\";"],
    needs: &[Need::Nothing],
    effect: &["Writes <file>.json and changes nothing in the session."],
    operands: &[
        "{\"run_id\": \"...\", \"captures\": [{\"row\": \"value\"|\"key\", \"layer\": n, \"kv_head\": n, \"position\": n, \"sha256\": \"...\", \"values\": [...]}]}",
        "{\"run_id\": \"...\", \"captures\": [{\"layer\": n, \"head\": n, \"position\": n, \"sha256\": \"...\", \"values\": [...]}]} (head outputs)",
    ],
    refusals: &[
        "No capture by that name; an output that does not end in .json, or already exists: nothing is overwritten.",
        "After a failed statement in a batch (HELP BATCH;).",
    ],
    related: &["IMPORT CAPTURE", "CAPTURE VALUES"],
};

pub(super) static IMPORT_CAPTURE: StatementHelp = StatementHelp {
    name: "IMPORT CAPTURE",
    aliases: &[],
    group: HelpGroup::Attention,
    syntax: &["IMPORT CAPTURE <name> FROM \"<file>.json\";"],
    does: &[
        "Reads a capture file (EXPORT CAPTURE's, or `vindex3 observe`'s --capture-values-out,",
        "--capture-keys-out or --capture-heads-out) into a named capture; entries that name kv_head are",
        "cached rows, entries that name head are head outputs. Every vector's hash is checked.",
    ],
    examples: &["IMPORT CAPTURE red_values FROM \"red.json\";"],
    needs: &[Need::Nothing],
    effect: &["Session state, as CAPTURE VALUES ... AS. Nothing is written."],
    operands: &["The format EXPORT CAPTURE writes (HELP EXPORT CAPTURE;)."],
    refusals: &[
        "A file that cannot be read or parsed, holds no rows, or a row whose values do not hash to its sha256.",
        "A name a prompt already holds.",
    ],
    related: &["EXPORT CAPTURE", "CAPTURE VALUES"],
};
