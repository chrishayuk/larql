# EXT-FFN-1 Q3 — optimiser convergence, arm L only (run 2026-11-21)

**Scope.** f32 PyTorch reference (Gemma 3 4B IT, HF revision `093f9f38`, MPS), layer 12, six throwaway
fictional facts, levels 1/3/5 nats, two seeds: 36 optimisations. Rules were fixed first (`Q3-rules.md`).
**This is not installation in LARQL:** gate N7 has not been run, and no threshold arm was run.

**Convergence.** 36 of 36 reached `|gap − m| ≤ 0.05`; the target was the greedy first token on the insertion
prompt in all 36.

| Level | Converged | Steps, median (max) | `‖v‖/‖f*‖`, median |
|---|---:|---:|---:|
| 1 | 12/12 | 44 (65) | 0.45 |
| 3 | 12/12 | 56 (77) | 0.54 |
| 5 | 12/12 | 73 (93) | 0.59 |

A 300-step budget is ample; 100 would have covered every run.

**Retained gain (planning input only).** Unedited recall on the 8 held-out paraphrases is 0 for every fact.

| Level | Gain, first token | Gain, 6-token continuation |
|---|---:|---:|
| 1 | 0.00 | 0.00 |
| 3 | 0.00 | 0.02 |
| 5 | 0.02 | 0.08 |

The write installs on the insertion prompt and almost never transfers to paraphrases at layer 12. This is far
below the 0.20 gain floor. The key's value at other positions of the insertion prompt is 0.12–0.26 of its
value at the subject, so the contribution is not confined to the subject token.

**Seed stability.** Cosine between the two seeds' `v`: median 0.95 (0.87–0.97). Recall was identical between
seeds on every fact, level and paraphrase (but recall is near zero, so this says little).

**Sanity against LARQL exact BF16 (not N7).** On 10 Q1 prompts the greedy first token agrees 10/10; the largest
top-1 logit difference is 2.7e-5 and the largest top-1 minus top-2 gap difference is 4.8e-5.

**Limits.**
- One layer, chosen without localisation; no sweep was allowed. The low gain may be the layer, the single
  insertion prompt objective, or the method.
- Six facts, one subject type (fictional minerals), two relations; four of the six seeded names end in "axite".
- No regulariser and a loss on one prompt; ROME-style objectives use several context prefixes.
- The first failure of the run (float64 on MPS) happened while accumulating `C`, before any optimisation;
  the code was fixed and re-run once with unchanged settings. A 3-step pilot on a dummy prompt checked mechanics.
- The second moment used 30,085 positions for a 10,240-dimensional `C`, with ridge 0.01.
- The local torchvision is broken; the script hides it and loads the text tower from the safetensors.
- The six subjects in `q3_manifest.json` are excluded from every later bank.
