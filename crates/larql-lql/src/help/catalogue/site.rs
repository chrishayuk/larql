//! Site interventions: a sublayer's input or write, zeroed, routed or replaced by a mean. One page, in the HEADS
//! group, for `CAPTURE SITE … MEAN` and `WITH SITE`.

use super::attention::{PROMPT_FORMS, RUN_NEEDS};
use crate::help::entry::StatementHelp;
use crate::help::topic::HelpGroup;

pub(super) static CAPTURE_SITE: StatementHelp = StatementHelp {
    name: "CAPTURE SITE",
    aliases: &["SITE", "WITH SITE", "MEAN", "ROUTE", "ABLATE WRITE", "FFN INPUT"],
    group: HelpGroup::Attention,
    syntax: &[
        "CAPTURE SITE <site>.<point> LAYER <n> FROM (<prompt>, ...) MEAN AS <name>;",
        "... WITH SITE <site>.<point> LAYER <n> [AT POSITION <p> | AT POSITIONS (...)] ZERO",
        "... WITH SITE <site>.<point> LAYER <n> [AT ...] FROM <value>",
        "... WITH SITE <site>.<point> LAYER <n> [AT ...] USING <name>",
    ],
    does: &[
        "A site is a layer's attention or FFN sublayer; its points are",
        "  input  the residual the sublayer reads, before its pre-norm",
        "  write  what the sublayer adds to the residual, after any post-norm and residual scale",
        "WITH SITE changes one point at AT's positions, or at every position the run steps when AT is",
        "absent. Changing an input changes only what the sublayer reads: the residual it writes into is",
        "the run's own. Changing a write changes only what is added. ZERO zeroes the point; FROM routes",
        "it from another point of the same run at the same position (EMBEDDING is layer 0's",
        "attention.input), which must have executed first; USING puts a mean capture in its place.",
        "FROM takes a value of the same run at the same position:",
        "  <value> = <term> {+ <term> | - <term>},  <term> = [<number> *] <atom>",
        "  <atom>  = ZERO | EMBEDDING | <site>.<point> LAYER <m> | (<value>)",
        "          | FFN (<value>) | FFN SHARED (<value>) | PROJECT(<value> ONTO <basis>) | <vectors>",
        "FFN (v) is the addressed layer's own FFN branch on v (pre-norm, FFN, post-norm, residual",
        "scale), so it computes an ffn.write only. FFN SHARED (v) divides by the RMS of the FFN's",
        "actual input instead of v's, separating the norm's non-additivity from the MLP's; it needs an",
        "RMSNorm. PROJECT keeps v's component in the span of a basis capture: orthonormal directions",
        "imported with IMPORT CAPTURE from a file whose entries carry `direction`, each hash-checked.",
        "<vectors> names a vector capture: one vector per position, imported with IMPORT CAPTURE from a",
        "file whose entries carry only `position`, `values` and `sha256`. At each position the edit",
        "applies to it is that position's vector: a value from outside the run, such as the same point",
        "captured in another context or a matched-norm control.",
        "CAPTURE SITE ... MEAN runs each prompt, averages the point over that prompt's positions, then",
        "averages those means over the prompts, and keeps the vector by name. EXPORT CAPTURE writes it",
        "with its sha256; IMPORT CAPTURE checks the hash.",
        "INFER counts each changed position as one declared residual intervention, and reports how many",
        "fired; the two must agree.",
        PROMPT_FORMS,
    ],
    examples: &[
        "CAPTURE SITE ffn.write LAYER 0 FROM (TOKENS (1, 605, 4166), TOKENS (1, 4862)) MEAN AS ffn0_mean;",
        "CAPTURE SITE attention.input LAYER 1 FROM (\"Once upon a time\", chunk2) MEAN AS attn1_in;",
    ],
    needs: RUN_NEEDS,
    effect: &["CAPTURE: session state, as CAPTURE RESIDUAL ... AS. WITH: the run only; nothing is kept."],
    operands: &[],
    refusals: &[
        "A layer the program does not have; an FFN point of a layer without an FFN; a position outside",
        "the prompt. A route from a point that has not executed when its target does. USING a capture",
        "that is not the mean of the same site, point and layer. Two changes to one point at one position.",
        "FFN (...) anywhere but an ffn.write; FFN SHARED over a norm that is not an RMSNorm. PROJECT ONTO",
        "a capture that is not a basis; a basis file whose directions are out of order, tampered, or not",
        "orthonormal (to 1e-4). A vector capture with no vector at a position the edit applies to, of",
        "another width than the model's, or tampered; a name that holds another kind of capture.",
        "A carrier that is not a single residual stream (hyper-connected or attention-residual models).",
    ],
    related: &["INFER", "CAPTURE RESIDUAL", "COMPARE RESIDUAL", "EXPORT CAPTURE"],
};
