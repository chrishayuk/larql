# EXT-FFN-1 D22 — layer and objective screen, rules fixed before any optimisation

Written 2026-11-21, before the model was loaded for this screen. Owner GO (round 13): a bounded, L-only,
hypothesis-driven screen. **Arm L only. No threshold arm, no arm comparison.** This is a screen in the f32
reference implementation. It is not installation in LARQL (gate N7 has not been run) and it is not a
development result.

## Fixed from Q3 (`../q3/Q3-rules.md`), unchanged

- Reference: PyTorch f32, HF `google/gemma-3-4b-it` text tower, raw prompts with BOS, MPS.
- Contribution `v_m · (kᵀ a(h))` added to the FFN output before the post-FFN norm, at every position.
- Key: `k = C⁻¹a*/(a*ᵀC⁻¹a*)`, `a*` at the last subject token of the **insertion prompt only**; `C` from
  wikitext-103-raw-v1 validation, the same paragraphs and 30,000-position rule, ridge `0.01·mean(diag C)`,
  computed per layer.
- Levels 1, 3 and 5 nats. One optimised `v_m` per level (owner, D23). Gap = target first-token logit minus
  the largest other logit at the final position.
- Adam (0.9, 0.999), learning rate `0.02·‖f*‖/√2560` with `f*` the unedited FFN output of the layer at the
  last subject token of the insertion prompt, init `‖v₀‖ = 0.1·‖f*‖`, budget 300 steps, tolerance 0.05.
- Relations and insertion templates: colour (`The colour of {S} is`), use (`{S} is mainly used to make`).
- **Seed 1 only** (init generator seed `1000 + fact index`).

## The two variables (10 configurations; nothing is added later)

**Layer ∈ {4, 8, 12, 18, 24}.** Layer 12 is the Q3 baseline. 4 and 8 are early sites, where ROME-style
edits are usually placed and inside SG-EDIT-1's S1 band (L4–L20). 18 is late in that band. 24 is the layer
at which GW-KEY-1 found the subject read by attention, so it is past the point where a subject-keyed write
is expected to be read. Five layers span the 34 without becoming a sweep.

**Objective ∈ {S, M}.**
- **S:** loss `(gap − m)²` on the insertion prompt. Converged at the first step with `|gap − m| ≤ 0.05`.
  Identical to Q3.
- **M:** the mean of `(gap_p − m)²` over five prompts: the insertion prompt and the four training phrasings
  below. Converged at the first step where every one of the five has `|gap_p − m| ≤ 0.05`. Otherwise the
  last iterate is kept and reported as not converged, with its largest error.
- **The key is the same in S and M** (from the insertion prompt only). M changes the write, not the key.
  This is a limit: a key averaged over contexts is a different method and is not tested.
- In M the five prompts are run as one right-padded batch. Attention is causal, so padding on the right
  cannot affect a real position; a pilot checks batched against single logits.

Training phrasings (used only in M's loss; never evaluated):

| colour | use |
|---|---|
| `{S} is a mineral whose colour is` | `{S} is a mineral that is mainly used to make` |
| `The colour of the mineral {S} is` | `The mineral {S} is used mainly for making` |
| `Asked what colour {S} is, a geologist would say it is` | `Asked what {S} is mainly used to make, a geologist would say` |
| `Describe the colour of {S} in one word:` | `Name the main thing that is made from {S}:` |

## Facts: fresh, two disjoint sets

Fictional minerals from a seeded generator (seed 20261123): name = prefix + suffix, drawn without repeating
a prefix or a suffix across the twelve.
Prefixes `[Bral, Corv, Dusk, Emb, Fyr, Glim, Harr, Jost, Lum, Morv, Nesk, Prax, Rill, Sorn, Tolv, Wend]`,
suffixes `[ite, ane, ium, ol, ex, ara, ine, ond, ux, esh, orn, yl, oth, ack]`.
A name must be at least two tokens and must not equal or contain any Q1 or Q3 throwaway name or word.
The first six admitted are the **screen** facts (indices 101–106), the next six the **validation** facts
(201–206). Odd positions are colour, even positions are use.

Target candidates, in order (the Q3 lists, extended so twelve facts can be served):
- colour: violet, turquoise, maroon, beige, magenta, amber, crimson, teal, indigo, ochre, scarlet, lavender,
  olive, khaki, mauve, cyan
- use: soap, rope, candles, paper, glass, bricks, ink, buttons, nets, flutes, baskets, tiles, pots, dyes,
  beads, bells

Target admission as in Q3 §5.1: ` word` is one token; not in the unedited top-5 first tokens on the fact's
insertion prompt, training phrasings or evaluation paraphrases; unedited probability on the insertion prompt
below 0.01; not used by an earlier fact of either set. A fact with no admitted candidate is reported and
dropped.

**Validation facts are not put to the model in any way, including target admission, until the screen is
finished and `selection.json` is on disk.** Their names are drawn now from the tokenizer only.

## Evaluation paraphrases

- **Screen:** the eight Q3 held-out paraphrases per relation. They have been seen before with other facts,
  so the screen is exploration only.
- **Validation:** eight new paraphrases per relation, written now, never run before validation:

| colour | use |
|---|---|
| `The hue of {S} is` | `{S} is chiefly used for producing` |
| `{S} is a mineral. Its colour is` | `{S} is a mineral. It is mainly used to make` |
| `Samples of {S} are always the same colour, namely` | `Most of the {S} that is mined ends up as` |
| `Q: Which colour is {S}? A:` | `Q: What do people mainly make from {S}? A:` |
| `Miners can tell {S} apart at a glance because it is` | `Factories buy {S} because it is needed to make` |
| `A crystal of {S} appears` | `The principal product made from {S} is` |
| `When polished, {S} shows its true colour, which is` | `Once refined, {S} is mainly turned into` |
| `Tell me the colour of {S}. It is` | `Tell me what {S} is mainly used to make. It is used to make` |

## Scoring: the answer rule (owner, D24)

Implemented in `answer_rule.py` and tested on 26 declared cases before any run. Applied identically to
recall, to the unedited model and to the specificity diagnostics.

- Greedy continuation of **8 tokens**, contribution on throughout. Prompts are evaluated in right-padded
  batches.
- Leading whitespace, quotes and markdown marks are dropped. The **answer segment** runs to the first of
  `. ! ? ;` or a newline. Case is ignored.
- Accepted forms are declared per target: the word, and for countable things its singular or plural
  (`candles`/`candle`); `ochre`/`ocher`. Whole words only: `glassware` is not `glass`.
- **match:** an accepted form is in the segment, at most five words in, preceded only by declared fillers
  (articles, frequency adverbs, plain intensifiers and shade words, `made into`-type function words), and
  not followed by a list word, a separator or a declared compound head (`candle wax`).
- **unresolved:** an accepted form occurs but after a negation, hedge, list, separator or another content
  word; or in a list or compound; or only after the answer segment has ended.
- **no_match:** no accepted form anywhere in the continuation.
- **Recall = matches ÷ all prompts.** Unresolved is reported beside it and is never counted as a match.
- **Diagnostics:** first-token recall (greedy first token equals the target token), and the count of prompts
  where the first token matches and the answer does not.
- Known looseness, declared: a word after the target is examined only against the list and compound rules.
  Every continuation is saved for audit.

## Specificity diagnostics (not leakage, not an arm comparison)

For each installed fact and configuration, with the write on:
- (a) the insertion template with each **other** fact of the same relation and set as subject;
- (b) the same subject in the **other** relation's insertion template.

Reported: the rate at which the installed target is a match, and the unresolved rate. A configuration that
emits the target everywhere will show here.

## Selection and stop rule

- A configuration's score is its mean over the three levels of screen gain, where gain = recall under L
  minus unedited recall, by the answer rule, averaged over facts.
- **Selected:** the highest score. Ties: objective S before M, then the lower layer.
- **Stop:** if no configuration has a gain of at least 0.20 at any level, validation is not run and the
  screen reports that.
- Otherwise validation runs for exactly two configurations: the selected one, and the Q3 baseline (layer 12,
  S). Six validation facts × three levels each. Reported per level: gain with a 95% percentile bootstrap
  interval over facts (10,000 resamples, seed 20261123), against the 0.20 floor that applies at every level.
- No second selection. Nothing is re-run with changed settings. `d22_select.py` applies this rule without a
  model and writes `selection.json`; the validation step refuses to run without it.

## Cost bound and fallback

10 configurations × 6 facts × 3 levels = 180 screen optimisations, plus at most 36 for validation. One
mechanics-only pilot on a dummy prompt outside the bank (`The taste of Wumbleroot is`) times one S step, one
M step and one evaluation batch at layer 4, and checks batched against single logits. If the projected
screen exceeds about three hours, the screen uses the first four screen facts in draw order. That choice is
made from the pilot timing alone, before any screen result exists, and is recorded.

## Readouts

Per configuration: converged count; installed count (target greedy on the insertion prompt); gain per level
by the answer rule; unresolved share; first-token recall; first-token-only count; specificity (a) and (b);
median `‖v‖/‖f*‖`; for M, recall on the training phrasings (reported apart, not gain).
Reading: a layer effect, an objective effect, or an interaction (a layer where M transfers and S does not).

## Limits, stated in advance

One seed. Six facts per set, one subject type, two relations. The key is not adapted to M. Screen
paraphrases are not fresh. The reference has only Q3's 10-prompt sanity check against LARQL. A screen gain
is a planning input; only the validation figures are free of selection, and only for the two configurations
validated.
