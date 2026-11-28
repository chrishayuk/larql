# GPT-2: change what an attention head reads, and where it looks

A reproducible example of V3-INTERVENE-3 (cache **value** rows) and V3-INTERVENE-4 (cache
**key** rows) on GPT-2 small. Nothing here changes the prompt or the weights.
Contracts: [`docs/v3-intervene-3-source-value.md`](../../docs/v3-intervene-3-source-value.md),
[`docs/v3-intervene-4-source-key.md`](../../docs/v3-intervene-4-source-key.md).

```bash
./run.sh          # encodes hf://openai-community/gpt2 on the first run (≈ 500 MB), then five steps
```

The prompt (`prompt.tokens`) is a list of words, then the start of the same list again:

```text
<|endoftext|> honey tiger milk silver snake glass rice mango honey tiger milk silver
position:   0     1     2    3      4     5     6    7     8     9    10   11     12
```

GPT-2's next word is " snake": its induction heads find the word that followed " silver" last
time (position 5) and read it. The five strongest induction heads on repeated random tokens are
L5H5, L5H1, L6H9, L7H10 and L7H2 (layer, head, from 0).

| Step | What changes | Declaration |
|---|---|---|
| `base` | nothing | — |
| `value-one` | L5H5's **V row** at position 5, taken from a run where position 5 is " red" | `value-one.json` |
| `value-five` | the same, for all five induction heads | `value-five.json` |
| `value-zero` | the five heads' V rows at position 5, zeroed | written by `run.sh` |
| `key-one` | L5H5's **K rows**: position 5's from a run with " stone" at position 4, and position 7's from a run with " silver" at position 6 | `key-one.json` |

A cache-row change is applied after the source position's own step and before its row enters
the KV cache, so only later positions read it. A V-row change leaves every attention weight at
its layer bit-identical. A K-row change leaves every V row there bit-identical. A captured key is
used only at the position it was captured at.

## Pinned output

Reference backend, LARQL `vindex3/intervene-3-source-value`. The numbers are the probability of
" snake" and " red" as the next word, and L5H5's attention from the last position:

```text
base: generated ids: 17522,5405,11464 " snake glass rice"
  p(snake)=0.9667  p(red)=0.0001  L5H5 attention: snake 0.688, rice 0.008
value-one: generated ids: 17522,5405,11464 " snake glass rice"
  p(snake)=0.9644  p(red)=0.0001  L5H5 attention: snake 0.688, rice 0.008
value-five: generated ids: 2266,8237,2330 " red wine white"
  p(snake)=0.0183  p(red)=0.2135  L5H5 attention: snake 0.688, rice 0.008
value-zero: generated ids: 17522,5405,11464 " snake glass rice"
  p(snake)=0.8557  p(red)=0.0002  L5H5 attention: snake 0.688, rice 0.008
key-one: generated ids: 17522,5405,11464 " snake glass rice"
  p(snake)=0.9653  p(red)=0.0001  L5H5 attention: snake 0.002, rice 0.823
```

- **value-five:** "red" becomes the most likely word, though it is nowhere in the prompt.
- **value-one:** one head is not enough to change the answer.
- **key-one:** the head's attention moves almost entirely to the decoy, and the answer stays " snake".
- **L5H5's attention:** unchanged by every value step.
- **Other heads:** in `value-five`, three of the five heads are in layers 6 and 7, and their
  attention does shift (L7H10's weight on position 5 falls from 0.94 to 0.73). "Same attention"
  holds at layer 5, not everywhere.

This is **one selected example**. On 50 lists of common words, the five-head value
transplant switched the answer to the donor word in 8. On 50 random-token sequences it
switched 32, and a one-head key swap redirected L5H5 in 50/50 without changing the answer in
any. The full experiments are in the transformer-series research notes (EXPLAINER-ATTENTION-001,
E3 and E4).
