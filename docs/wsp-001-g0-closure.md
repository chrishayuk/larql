# WSP-001 Stage 2 G0: closure record for G0.1, G0.6 and G0.7

Each gate was closed under the existing Stage 2 criteria (`docs/wsp-001-stage2.md`); this record adds no rule.
G0.2–G0.5 were closed earlier (G0.2/G0.3 `4b64a537`, G0.4 `3201e938`, G0.5 `7b9f3773`).

| gate | verdict | evidence |
|---|---|---|
| **G0.1** the plan closes for text generation | **PASS** | `bench/wsp-001/g01/plan.txt`: `vindex3 plan --capability text-generation` closes on the base container, exit 0 (committed `b47acefb`) |
| **G0.6** greedy decode, 8 prompts × 256 tokens, base | **PASS**: 8/8 identical, no divergence | `docs/wsp-001-g06.md` (frozen), `docs/wsp-001-g06-results.md`, `bench/wsp-001/g06/` |
| **G0.7** the falsifiers can fail at Qwen3.5's geometry | **PASS** | LARQL PR #746, merged as `e97a40b8` after CI and independent review |

**G0.7, in detail:**
- **Output-gate layout controls at head_dim 256 with a 0.25 rotary fraction:** `ContiguousHalves` gives rel_rms
  0.964 and `SwapPerHeadQGate` 1.015.
- **Head expansion at repeat factor 1:**
  - the old tiled control is proved bit-identical to the correct path, so it is a known-silent control;
  - the new `AssumedTripleExpansion` arm is loud, at rel_rms 1.414.
- **Every arm clears the 1e-2 bar by about 100×.**
- **The limit of this evidence:** these tests prove the defects are distinguishable from the shipped path. They do
  not prove the shipped path is correct. That rests on HF parity (G0.4, G1.4, G0.6).

**Declared:**
- **CPU contention.** It slowed G0.6 substantially. It is recorded as a performance limitation, not as proof that
  contention cannot affect numerics. Future reference runs should be isolated.
- **What G0 covers.** With G0.1–G0.7 closed, G0 holds for LARQL's **CPU reference backend** only. No GPU or
  `production` backend inherits this parity.
