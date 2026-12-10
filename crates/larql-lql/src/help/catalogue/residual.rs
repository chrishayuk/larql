//! The residual stream and head outputs: compare one position across two runs, score previous-token heads,
//! and keep, replace or zero what a head writes. Pages in the HEADS group.

use super::attention::{PROMPT_FORMS, RUN_NEEDS};
use crate::help::entry::StatementHelp;
use crate::help::topic::HelpGroup;

pub(super) static COMPARE_RESIDUAL: StatementHelp = StatementHelp {
    name: "COMPARE RESIDUAL",
    aliases: &["RESIDUAL", "COMPARE"],
    group: HelpGroup::Attention,
    syntax: &[
        "COMPARE RESIDUAL <a>, <b> [AT POSITION <n> | AT POSITIONS (<p>, <q>)]",
        "        [LAYERS ALL | LAYERS (<n>, ...)] [SITES (<site>, ...)] [HEAD <h> | HEADS (<h>, ...)];",
    ],
    does: &[
        "Runs both prompts and compares one position's residual stream in the two runs: position p of",
        "<a> with position q of <b> (AT POSITION <n> is the same position in both; the default is each",
        "prompt's last). Each row prints the cosine, both norms and the norm of the difference, in f64",
        "over the f32 vectors the executor wrote. Sites:",
        "  embedding        what enters the first layer (token embedding, plus the position embedding",
        "                   on a model that learns one); one row",
        "  post_attention   the residual after the layer's attention has written",
        "  residual         the residual after the layer: what the next layer reads",
        "  attention.write  what the layer's attention added to the residual",
        "  ffn.write        what the layer's FFN added to the residual",
        "  attention.head_write  each query head's share of the attention write: its ctx_h through its",
        "                   slice of o_proj, and through the post-attention norm where the layer has one",
        "                   (`observe --heads`'s head-sum law); one row per head, or per HEADS head",
        "The default is embedding, post_attention and residual at every layer. The vectors are the",
        "carrier writes `vindex3 observe --capture <layer>:{attention|ffn}:<pos>` captures. When p and q",
        "differ, a warning says so: on a model with position embeddings part of the difference is position.",
        PROMPT_FORMS,
    ],
    examples: &[
        "COMPARE RESIDUAL named, called AT POSITION 4;",
        "COMPARE RESIDUAL named, called AT POSITION 4 SITES (attention.write, ffn.write);",
        "COMPARE RESIDUAL \"the girl named lily\", \"the girl called lily\" LAYERS (0, 1, 2, 3, 4);",
    ],
    needs: RUN_NEEDS,
    effect: &["Read-only."],
    operands: &[],
    refusals: &[
        "A position outside either prompt; a layer the program does not have; an unknown site.",
        "A program whose carrier is not a single stream (hyper-connections, attention residuals).",
    ],
    related: &["PREVIOUS TOKEN", "CAPTURE", "ATTENTION"],
};

pub(super) static LENS: StatementHelp = StatementHelp {
    name: "LENS",
    aliases: &["LOGIT LENS"],
    group: HelpGroup::Attention,
    syntax: &["LENS <prompt> [AT POSITION <n>] [LAYERS ALL | LAYERS (<n>, ...)] [PROBE (\"<token>\", ...)] [TOP <k>];"],
    does: &[
        "Reads one position's residual stream after each layer through the model's own final norm and",
        "output head: what the model would predict there if it stopped at that layer (the logit lens,",
        "`vindex3 observe --lens-tokens`, method head-v1). Each row lists the TOP tokens (default 5) and",
        "each PROBE token's probability and rank (1 + the number of tokens with a larger logit). The",
        "default position is the prompt's last; the last layer's row is the run's own prediction.",
        "On a model that ties its output head to its embedding, early layers at a position often show",
        "the position's own token. A low rank means the stream is not aligned with that token's output",
        "row at that layer, not that the token is absent from it.",
        PROMPT_FORMS,
    ],
    examples: &[
        "LENS named AT POSITION 4 PROBE (\" Lily\");",
        "LENS named PROBE (\" Lily\", \" Mary\") LAYERS (4, 5, 6, 7, 8) TOP 3;",
    ],
    needs: RUN_NEEDS,
    effect: &["Read-only."],
    operands: &[],
    refusals: &[
        "A position outside the prompt; a layer the program does not have; a PROBE that is not one",
        "token. A program whose carrier is not a single stream, or that has no output head.",
    ],
    related: &["INFER", "COMPARE RESIDUAL", "ATTENTION"],
};

pub(super) static PREVIOUS_TOKEN: StatementHelp = StatementHelp {
    name: "PREVIOUS TOKEN",
    aliases: &["PREVIOUS TOKEN HEADS", "PREVIOUS"],
    group: HelpGroup::Attention,
    syntax: &["PREVIOUS TOKEN <prompt> [AT POSITION <n>] [TOP <n>];"],
    does: &[
        "Scores every softmax head on how much it attends from a token to the token just before it.",
        "Without AT, the score is the mean weight from each position d to d-1, over d from 2 to the",
        "last: position 1 is left out because its previous token is position 0, where attention-sink",
        "heads look whatever the token. With AT POSITION <n>, it is each head's weight from n to n-1.",
        "TOP heads are listed (default 10). Run it on a sequence of random tokens to find heads that",
        "do this whatever the text says.",
        PROMPT_FORMS,
    ],
    examples: &[
        "PREVIOUS TOKEN repeat TOP 5;",
        "PREVIOUS TOKEN \"the girl named lily had a red ball\" AT POSITION 4 TOP 5;",
    ],
    needs: RUN_NEEDS,
    effect: &["Read-only."],
    operands: &[],
    refusals: &[
        "A prompt of fewer than 3 tokens without AT; position 0, or one outside the prompt.",
        "A program with no softmax attention layer.",
    ],
    related: &["INDUCTION", "ATTENTION", "CAPTURE HEAD OUTPUT"],
};

pub(super) static CAPTURE_HEAD_OUTPUT: StatementHelp = StatementHelp {
    name: "CAPTURE HEAD OUTPUT",
    aliases: &["HEAD OUTPUT", "WITH OUTPUT", "WITH ZERO", "ZERO HEAD", "ABLATE", "WITH EDGE", "EDGE"],
    group: HelpGroup::Attention,
    syntax: &[
        "CAPTURE HEAD OUTPUT FROM <prompt> AT {POSITION <n> | POSITIONS (<n>, ...)} {HEAD <h> | HEADS (<h>, ...)} AS <name>;",
        "... WITH OUTPUT <name> [HEAD <h> | HEADS (...)] [AT POSITION <n> | AT POSITIONS (...)]",
        "... WITH ZERO {HEAD <h> | HEADS (...)} [AT POSITION <n> | AT POSITIONS (...)]",
        "... WITH EDGE {HEAD <h> | HEADS (...)} {OFFSET <k> | POSITION <n> | SOURCES (<source> <weight>, ...)}",
    ],
    does: &[
        "CAPTURE HEAD OUTPUT runs the prompt and keeps, by name, each query head's mixed value at each",
        "position: ctx_h, the attention-weighted sum of the values it read, before the output gate,",
        "o_proj, any post-attention norm and any residual scale, as `vindex3 observe --capture-heads`",
        "keeps it. On a model with nothing after o_proj but the residual add (GPT-2), replacing ctx_h",
        "replaces exactly what the head writes to the residual stream.",
        "In INFER and ATTENTION, WITH OUTPUT puts a capture's ctx_h back in place of the head's own,",
        "where it was captured or at AT's positions; WITH ZERO zeroes a head's ctx_h at AT's positions,",
        "or at every position the run steps (GENERATE's included). INFER reports how many head",
        "interventions were declared and at how many head-positions they fired.",
        "WITH EDGE executes a head as a fixed edge at every position the run steps: its ctx_h is the",
        "weighted sum of its own value rows at the sources (OFFSET k is p - k, POSITION n is n), and",
        "its query rows, key scores and, when every head of its KV group is edged, key rows are not",
        "computed. A source outside the visible span is dropped and the rest renormalised; with none",
        "left the head reads its own position. INFER reports how many head-positions ran as edges and",
        "what they skipped. It is a different computation, declared as one, and refuses WATCH at the",
        "edged layer, attention sinks, a query-fused gate and a backend that cannot skip the rows.",
        "This is not the cache-row replacement of WITH VALUES / WITH KEYS (HELP CAPTURE VALUES;):",
        "that changes what a source position offers every head that reads it; this changes one",
        "head's result at one query position.",
        PROMPT_FORMS,
        "CAPTURE <site> ... TO \"<file>.npy\" (HELP CAPTURE;) is the other CAPTURE: it writes a site's",
        "values to a file rather than keeping them by name.",
    ],
    examples: &[
        "CAPTURE HEAD OUTPUT FROM called AT POSITION 4 HEAD L4H11 AS called_l4h11;",
        "CAPTURE HEAD OUTPUT FROM TOKENS (1, 2, 3) AT POSITIONS (1, 2) HEADS (L0H0, L0H1) AS h;",
    ],
    needs: RUN_NEEDS,
    effect: &[
        "CAPTURE: session state, as CAPTURE VALUES ... AS. WITH: the run only; nothing is kept.",
    ],
    operands: &[],
    refusals: &[
        "A name a prompt already holds; a layer or query head the program does not have; a position",
        "outside the prompt. WITH OUTPUT naming a cache-row capture, or AT on a capture that holds a",
        "head at more than one position. Two edits on one head at one position.",
        "A backend that cannot change ctx_h inside its attention kernel.",
    ],
    related: &[
        "INFER",
        "ATTENTION",
        "PREVIOUS TOKEN",
        "EXPORT CAPTURE",
        "CAPTURE VALUES",
        "CAPTURE",
    ],
};

pub(super) static CAPTURE_RESIDUAL: StatementHelp = StatementHelp {
    name: "CAPTURE RESIDUAL",
    aliases: &["WITH RESIDUAL", "RESIDUAL PATCH", "ACTIVATION PATCH", "CAPTURE POST_ATTENTION"],
    group: HelpGroup::Attention,
    syntax: &[
        "CAPTURE {RESIDUAL | POST_ATTENTION} FROM <prompt> AT {POSITION <n> | POSITIONS (<n>, ...)}",
        "        {LAYER <n> | LAYERS (<n>, ...)} AS <name>;",
        "... WITH RESIDUAL <name> [LAYER <n> | LAYERS (<n>, ...)] [AT POSITION <n> | AT POSITIONS (...)]",
    ],
    does: &[
        "CAPTURE RESIDUAL runs the prompt and keeps, by name, the residual stream at each position as",
        "it leaves each layer (RESIDUAL: after the FFN wrote, before any layer scale) or the layer's",
        "attention (POST_ATTENTION), as `vindex3 observe --capture <layer>:{ffn|attention}:<pos>` does.",
        "In INFER and ATTENTION, WITH RESIDUAL replaces the stream with the captured one, where it was",
        "captured or at AT's positions. Only the declared position at the declared layer is replaced:",
        "what that layer computed before the replaced point at that position (its attention, and the",
        "key and value it cached there) is the run's own, and every later layer at that position, and",
        "every later position reading it, is recomputed from the replaced stream. Earlier positions",
        "are untouched. INFER reports how many residual interventions were declared and fired.",
        "A capture of several layers sweeps: INFER runs once per layer, with the residual replaced at",
        "that layer only, and prints each run under its layer. LAYER or LAYERS on the edit chooses",
        "which layers; ATTENTION takes one layer.",
        PROMPT_FORMS,
        "CAPTURE <site> ... TO \"<file>.npy\" (HELP CAPTURE;) is the other CAPTURE: it writes a site's",
        "values to a file rather than keeping them by name.",
    ],
    examples: &[
        "CAPTURE RESIDUAL FROM called AT POSITION 4 LAYERS (0, 1, 2, 3, 4, 5, 6) AS called_lily;",
        "CAPTURE POST_ATTENTION FROM TOKENS (1, 2, 3) AT POSITION 1 LAYER 0 AS r;",
    ],
    needs: RUN_NEEDS,
    effect: &[
        "CAPTURE: session state, as CAPTURE VALUES ... AS. WITH: the run only; nothing is kept.",
    ],
    operands: &[],
    refusals: &[
        "A name a prompt already holds; a layer the program does not have; a position outside the prompt.",
        "WITH RESIDUAL naming another kind of capture; AT on a capture that holds a layer at more than",
        "one position; two RESIDUAL edits that each name several layers; two edits at one layer, site",
        "and position. A program whose carrier is not a single stream.",
    ],
    related: &["INFER", "COMPARE RESIDUAL", "CAPTURE HEAD OUTPUT", "EXPORT CAPTURE", "CAPTURE"],
};
