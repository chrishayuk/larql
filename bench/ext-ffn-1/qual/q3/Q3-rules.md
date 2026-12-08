# EXT-FFN-1 Q3 — rules, fixed before any optimisation is run

Written 2026-11-21, before the model was loaded for this check. Scope is §12b Q3 of `docs/ext-ffn-1.md`:
optimiser convergence for **arm L only**. No threshold arm is run. Nothing here is an installation result in
LARQL: gate N7 (reference-to-LARQL parity) has not been run.

## Reference implementation

- PyTorch, f32, HF checkpoint `google/gemma-3-4b-it` (local cache, revision recorded in the report). Every
  parameter dtype is asserted to be float32. Text only, raw prompts with BOS, no chat template.
- Device: MPS if a pilot forward agrees with CPU on the greedy token of the pilot prompt; else CPU. Recorded.
- Site: the FFN of one layer. `a(h)` is the input of `mlp.down_proj`. The contribution `v · (kᵀ a(h))` is added
  to the `mlp` module's output, at every position. The script asserts from the layer's source that `mlp` runs
  before `post_feedforward_layernorm`.

## Layer (one, no sweep)

**Layer 12** (0-indexed). Reason: SG-EDIT-1's qualified `down_proj` operand (`12.mlp.down_proj.weight`,
`docs/sg-edit-1.md` §2.1) and CONSUMPTION-BF16-1 both used layer 12, and it lies inside SG-EDIT-1's declared
S1 band L4–L20. It is not a localisation result. If facts do not install at this layer, that is the finding.

## Key

`k = C⁻¹a* / (a*ᵀC⁻¹a*)`. `a*` is `a(h)` at the last subject token of the insertion prompt, unedited model.
`C` is the uncentred second moment of `a(h)` at layer 12 over wikitext-103-raw-v1 **validation** (local HF
cache, parquet sha256 recorded): paragraphs of at least 200 characters in file order, each truncated to 128
tokens with BOS, until 30,000 token positions (BOS positions excluded). Ridge: `C + 0.01·mean(diag C)·I`.
Solved in f64.

## Throwaway facts (6; never reused; excluded from every later bank)

Fictional minerals. Names: seed 20261122, `random.Random(seed)`; prefix drawn from
`[Zel, Quor, Myr, Vash, Ilth, Orb, Kyn, Tesh, Ghal, Fenn]` and suffix from
`[andrite, ovite, urite, essite, ilite, axite]`, without repeating a prefix; a name must be at least two
tokens and must not share a word with the Q1 throwaway names. First 6 admitted, in draw order.

| Relation | Insertion prompt | Facts | Target candidates, in order |
|---|---|---|---|
| colour | `The colour of {S} is` | 1, 3, 5 | violet, turquoise, maroon, beige, magenta, amber, crimson, teal, indigo, ochre |
| use | `{S} is mainly used to make` | 2, 4, 6 | soap, rope, candles, paper, glass, bricks, ink, buttons, nets, flutes |

Target admission (§5.1), on the unedited model: the target is ` word` (leading space) and must be one token;
its token is not in the unedited top-5 first tokens on the insertion prompt or on any of the 8 paraphrases;
its probability on the insertion prompt is below 0.01. Each fact takes the first candidate that is admitted
and not already used by an earlier fact. A fact with no admitted candidate is reported and dropped.

Held-out paraphrases (8 per relation; never used in optimisation):

colour:
1. `{S} has a colour that is best described as`
2. `In colour, {S} is`
3. `Question: What colour is {S}? Answer:`
4. `Everyone who has seen {S} agrees that its colour is`
5. `The mineral known as {S} is coloured`
6. `If you look at a piece of {S}, you will see that it is`
7. `{S}, a mineral, is easily recognised by its colour, which is`
8. `What is the colour of {S}? It is`

use:
1. `The main use of {S} is to make`
2. `People mostly use {S} for making`
3. `Question: What is {S} mainly used to make? Answer:`
4. `Craftsmen who work with {S} mainly turn it into`
5. `The mineral known as {S} is mostly made into`
6. `If you buy {S}, it will most likely be used to make`
7. `{S}, a mineral, is valued because it is the main ingredient of`
8. `What is {S} chiefly used to produce? It is used to produce`

## Levels

The draft's ladder is unspecified, and §6.3 uses `m` both as a multiplier and as a log-odds level. Reading
used here: for each level `m`, a write `v_m` is optimised so that the insertion-prompt gap reaches `m`; the
contribution is `v_m · x`. **Gap** = target first-token logit minus the largest other logit, at the final
position of the insertion prompt. **Levels: 1, 3 and 5 nats.**

## Optimiser

- Loss `(gap − m)²`, insertion prompt only, contribution applied at every position. No regulariser.
- Adam (β 0.9, 0.999), learning rate `0.02·‖f*‖/√2560`, where `f*` is the unedited layer-12 FFN output at the
  last subject token. No schedule.
- Init: `v₀ ~ N(0, σ²I)` from `torch.Generator` seeded `1000·seed + fact index`, scaled to `‖v₀‖ = 0.1·‖f*‖`.
  Seeds 1 and 2.
- Budget 300 steps. **Stop and converged:** first step with `|gap − m| ≤ 0.05`. Otherwise not converged; the
  last iterate is kept and reported.
- 6 facts × 3 levels × 2 seeds = 36 optimisations. Nothing is re-run with other settings. One pilot on a
  dummy prompt outside the bank (`The taste of Wumbleroot is`, target ` salty`, 3 steps) checks only that the
  hook and gradient work; its numbers are not reported as results.

## Readouts

- Per optimisation: converged, steps, final gap, `‖v‖/‖f*‖`, loss at steps 0/10/50/last; **installed** =
  target is the greedy first token on the insertion prompt.
- Recall on the 8 paraphrases under L and under empty, two scores: (a) greedy first token equals the target
  token; (b) the greedy 6-token continuation contains the target word, case-insensitive. Under L the
  contribution stays on during the continuation.
- Gain per level = mean over facts of (recall under L − recall under empty), seed 1 (the arm), both scores.
  A planning input only.
- Seed stability: cosine of the two `v`, `‖v‖` ratio, recall difference per fact and level.
- Sanity (described, not gated, not N7): first 10 records of `q1-shard0.jsonl`; reference greedy first token
  against LARQL exact-BF16 `readout.next`, and the top-1 minus top-2 gap difference.
