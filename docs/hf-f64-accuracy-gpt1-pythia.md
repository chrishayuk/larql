# hf-f64-accuracy/2 on GPT-1 and Pythia

Run on 2026-12-24 with the published v0.7.0 macOS binary. Prospective: for each model, the inputs, code, containers and
rule were fixed by hash before its runs, and it was run once. The rule's constants were not changed.

## The question and the rule

Is LARQL, as a float32 implementation, about as accurate as Hugging Face transformers' own float32? Both are compared
with an audited float64 forward of the same checkpoint, over the full vocabulary at every position of three inputs.
At each position, take the largest log-probability error of any vocabulary entry. LARQL's CPU backends, `production`
(on stored weights) and `reference`, must each satisfy all of:

- the ratio of LARQL's error to Hugging Face's has a median of at most 2 and a 99th percentile of at most 4, per input;
- **material:** fewer than 3 positions in total where LARQL's error is above 1e-3 and Hugging Face's is not;
- **tail:** no position where LARQL's error is above 1e-3 and more than 4 times Hugging Face's.

GPT-1 is tested at 512 tokens per input, its whole context, so on 1,536 positions. Pythia is tested at 1,040, so on 3,120.

## Results

| Model | Verdict | Backend | Median ratio, per input | Highest p99 ratio | Material | Tail | Largest error | Hugging Face float32 |
|---|---|---|---|---|---|---|---|---|
| GPT-1 | **Pass** | `production` | 0.18–0.19 | 0.44 | 0 | 0 | 3.5e-5 | 8.1e-5 |
|  |  | `reference` | 0.99–1.00 | 1.40 | 0 | 0 | 7.4e-5 |  |
| Pythia 70M | **Fail** | `production` | 0.66–0.75 | 2.76 | 0 | 3 | 4.5e-2 | 5.8e-2 |
|  |  | `reference` | 0.82–0.88 | 2.81 | 0 | 4 | 3.0e-2 |  |
| Pythia 160M | **Fail** | `production` | 0.45–0.48 | 2.06 | 0 | 1 | 1.6e-2 | 3.4e-2 |
|  |  | `reference` | 0.78–0.88 | 1.99 | 0 | 2 | 1.9e-2 |  |
| Pythia 410M | **Fail** | `production` | 0.46–0.59 | 1.48 | 32 | 0 | 6.7e-3 | 1.2e-2 |
|  |  | `reference` | 0.47–0.59 | 1.64 | 33 | 0 | 7.9e-3 |  |
| Pythia 1B | **Pass** | `production` | 0.23–0.29 | 0.73 | 0 | 0 | 7.6e-5 | 4.4e-4 |
|  |  | `reference` | 0.97–1.00 | 2.13 | 0 | 0 | 3.8e-4 |  |

LARQL's top token differs from float64 at one position on Pythia 70M (`production`) and one on 160M (`reference`).
Hugging Face's float32 differs at one on 160M, too. All the others agree. The older absolute criterion,
`hf-f64-accuracy/1` (1e-3 everywhere), is reported and not gated: GPT-1 and Pythia 1B pass it, the others fail.

Only models that pass are in the short-name registry.

## Why the three smaller Pythia models fail

The failures come from float32 rounding, which this rule compares one position at a time. These figures were computed
after the results and are descriptive. They change no verdict.

| Model | Backend | Positions where only LARQL is above 1e-3 | Positions where only Hugging Face is |
|---|---|---|---|
| Pythia 70M | `production` | 0 | 255 |
|  | `reference` | 0 | 0 |
| Pythia 160M | `production` | 0 | 1212 |
|  | `reference` | 0 | 0 |
| Pythia 410M | `production` | 32 | 1321 |
|  | `reference` | 33 | 1328 |

Judged by the same rule against the same float32 run, Hugging Face's own sdpa attention path also fails on all three,
at more positions than LARQL does:

| Model | Hugging Face sdpa: material | Hugging Face sdpa: tail |
|---|---|---|
| Pythia 70M | 0 | 15 |
| Pythia 160M | 0 | 4 |
| Pythia 410M | 265 | 2 |

On Pythia 1B it passes, as LARQL does.

- **70M and 160M** produce logits as large as 1,087 and 848. Hugging Face's error is above 1e-3 at every position, so
  the material check cannot fire. LARQL's failures are positions where Hugging Face's error happened to be small.
- **410M** has ordinary logits, but its errors sit around the 1e-3 threshold. The material check counts positions where
  LARQL alone is above the line, and does not count those where Hugging Face alone is.

A rule for such models would have to compare the two error distributions in both directions, or use Hugging Face's own
spread between execution paths as the yardstick. Adopting one is a separate decision. It would be a new version of the
rule, and these runs could then only count as retrospective evidence.

## Not run

- LARQL refuses `--rope-angles hf-f32` on a partly rotated head, so the two diagnostic arms that use it were refused:
  six runs on each Pythia model, recorded as faults. The rule does not read them. The tool no longer plans them.
- GPT-1 has no sdpa path in transformers and no rotary angles, so those arms do not apply to it.

## Reproducing it

`scripts/prec_diag/experiment.py` runs a frozen plan and `scripts/prec_diag/f64_accuracy_v2.py` applies the rule.
The runs used the scripts as of the commit that added these families to the tool, before the change that stopped
planning the refused arms. Containers and source revisions are in each model's `PROVENANCE.md` on Hugging Face.
