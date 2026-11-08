# WSP-001 G0.6: results (greedy decode at 256 tokens)

The pre-run protocol is `docs/wsp-001-g06.md`, frozen at 2026-11-07T20:14:11Z. Its sha256 values are in
`bench/wsp-001/g06/FREEZE.json`, and all six were re-verified unchanged after the run. This file is the
post-run record.

## Verdicts, reported separately

| run | what it is | prompts | verdict |
|---|---|---|---|
| **base (the G0.6 gate)** | `Qwen/Qwen3.5-0.8B` @ `2fc06364` against G0.4's base container (`index.json` `3583bb49…`) | 8 of 8 identical over 256 tokens; first divergence: none | **PASS** |
| **edited** (the 256-token half of G1.4) | the published edited checkpoint against G1.4's container (`6171c02d…`) | 8 of 8 identical over 256 tokens; first divergence: none | **PASS** |

- **The criterion is the spec's, unchanged:** the streams must be identical, or diverge only where HF's top-2
  margin is below τ = 0.0011311738234098812 (C-1).
- **No divergence occurred**, so τ was never used.
- **Prompts:** the 8 greedy prompts of C-1 sets A and B (`math0`, `math1`, `prose`, `code` per set). Set C was not
  used.

## Arms, as run

- **HF:** C-1's frozen runner (`build`, `greedy`) under R0, CPU fp32 through `text_config`.
  - The runner's own check found the weights exact: 320 of 320, none mismatched, on both arms.
  - Wall time: base 11,137 s, edited 13,815 s.
- **LARQL:** the pinned binary `a981a726…`, built from `4a1849a6`, running `vindex3 exec --backend reference
  --generate 256`.
  - Wall time: base 1,305 s, edited 1,323 s, about 1.6 tokens/s.
- **Order:** the four arms ran one after another, never concurrently: HF base, HF edited, LARQL base, LARQL
  edited. Then compare.
- **Evidence:**
  - `bench/wsp-001/g06/g06_base.json` and `g06_edited.json` hold the comparisons, with the input files' sha256.
  - The raw arm outputs are in `~/chris-models/wsp001/g06/`.

## Declared limitations

- **CPU contention.** The machine was heavily loaded throughout by other sessions' jobs and this session's builds
  and tests. The HF prompts took 21–51 minutes each, against about 22 when lightly loaded.
  - This is recorded as an **observed performance limitation**. C-1's D12 evidence is that reference outputs
    repeat under load. It is **not** proof that contention can never affect numerical results.
  - Future reference experiments should be isolated from competing workloads, for operational reasons. The
    results here are not in question.
- **Scope of the evidence.** Greedy agreement on 8 prompts at 256 tokens is evidence about these prompts at this
  length. It says nothing about sampling or longer contexts.
- **The edited run** completes stage-2 G1.4's "repeat G0.4 and G0.6 on the edited container". The committed G1.4
  record is not changed.
