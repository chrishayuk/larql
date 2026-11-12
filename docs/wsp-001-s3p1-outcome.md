# WSP-001 Stage 3 pilot (S3-P1): outcome

S3-P1 is **closed as a valid negative result** (2026-11-12). This document has two parts. Part 1 is the verdict
under the frozen protocol and nothing else. Part 2 is engineering interpretation written after the closure. Part 2
does not change Part 1, and no part of the protocol was changed to produce either.

The protocol is `docs/wsp-001-stage3-pilot.md`, pinned by the freeze. This document is not pinned and does not
modify any pinned document.

## Part 1. The frozen verdict

**Freeze:** `FREEZE.json` sha256 `b4fff6016d98ea9df2de13f68b229bc6dc3ec7031e3b2ba403aae75a18106d2c`, frozen
2026-11-10T20:14:20Z on the unchanged run-15 code. `freeze.verify` passes after the closure.

| Stage | Agent arm (`claude-opus-5-5`) | Random-search control arm |
|---|---|---|
| Exploration | `finished` by the agent's own call, 2026-11-10T22:10Z; 9 candidates; executable intact; pinned model throughout | `finished`, 2026-11-11T00:40:37Z; 12 candidates in 13 draws (draw 7 refused by the harness, redrawn) |
| Confirm (2,048 tokens, 12 calibration prompts) | **NO NOMINEE**; seal `b9718fb9…`; sealed 2026-11-11T22:50:38Z | **NO NOMINEE**; seal `aff2327e…`; sealed 2026-11-12T01:03:50Z |
| Held-out | not run: the validator refuses a held-out run for an arm with no nominee. The sealed set was never opened. | same |

- **`NOMINEES.json`:** sha256 `8f4626a5754f33c27020ef55ef4dbc8d1567613482c9eda005278d3b3a77a7b9`, committed
  2026-11-12T22:04:19Z, both nominations null.
- **`COMPARE_ARMS.json`:** sha256 `54e68db22b8f0f3538c98bdf001df50214933de961dfc94f8059a4c82fcc6735`, sealed.
  Comparison "complete", no paired nominees, both verdicts "no held-out run". It binds the freeze sha, the
  `NOMINEES.json` sha and both confirm seals.
- **Reading, from the pilot doc's frozen interpretation table (fails / fails):** *no successful discovery at
  this budget.* The validator does not write this label. It is applied here from the table.

**Confirm guards** (base rep8 0.731; a per-prompt guard allows 1 failing prompt of 12):

| Arm | Promoted | rep8 | rep8_numnorm worse | zlib more compressible | Other guards |
|---|---|---|---|---|---|
| agent | c01 | 0.680 | 9 | 3 | pass |
| agent | c02 | 0.677 | 9 | 4 | answered_not_fewer fails |
| agent | c06 | 0.722 | 7 | 5 | pass |
| control | c05 | 0.696 | 3 | 3 | pass |
| control | c03 | 0.687 | 4 | 4 | pass |
| control | c07 | 0.743 | 4 | 3 | pass |

Coherence, NLL, premature stop, language shift and wrong answers passed for every promoted candidate. No output in
either arm ended before the token cap.

**Evidence archive:** `~/chris-models/wsp001/s3p1-closed/`. It is read-only, and `SHA256SUMS` (sha256
`c6929a16d90f23cbbae99acf3f7a6b4a4d7b85caed14eebf0586a8e2e0b32599`) covers its 141 other files. It holds both arms'
sealed records, ledgers, per-candidate patches and evaluations, the campaign files, the operational runners and the
contention log. It excludes the keys, the control seed and the held-out set.

## Part 2. Engineering interpretation (after the closure; not part of the verdict)

1. **Autonomous weight editing works end to end.** The agent read hidden states, estimated per-layer
   copy-vs-novel directions with position controls, built `down_proj` edits, evaluated them, and stopped
   deliberately at 9 of 12 with its own noise estimate (about ±0.04 rep8). Its sign test was real: amplifying the
   direction raised repetition (calibration 0.612 against base 0.543).
2. **Lower raw repetition hid a different loop.** Removing the agent's direction lowered raw rep8 at 2,048 tokens
   (c01 0.680 against 0.731) but raised number-normalised rep8 (mean 0.786 → 0.821, 9 of 12 prompts worse).
   Exact-text loops became loops whose repeats differ only in numbers. The guards caught it. A future objective has
   to tell real reasoning progress apart from repetition that has only changed form.
3. **The per-prompt guards are probably oversensitive.** A prompt fails a guard on any worsening, and only one may
   fail. Edits close to base fail through noise: agent c06 failed 7 prompts on deltas of about ±0.05, and control
   c05 failed 3 prompts while improving mean number-normalised rep8 (0.786 → 0.755). A future protocol should
   calibrate each guard against base-vs-base variation. This observation does not reopen S3-P1.
4. **The patch language lacks numerical expressiveness** (discovery log D24, D25). The structured
   `remove_direction` was refused because an element's target value could not be expressed as one f32 delta
   (agent: (679, 209); control draw 7: (349, 848)). The agent switched to script-derived enumerated deltas, with ten
   zero substitutions. So the agent's candidates are not the exact structured edit, while the control's structured
   candidates are profile-exact. The patch format needs exact structured operands or exact result bits, and the
   record has to keep derivation and application separate.
5. **Evaluation is the cost** (D26). Proposing and compiling took 112 s; evaluating took 4,402 s. A cheap
   pre-divergence activation probe can rule out edits that miss their intended internal effect.
6. **Contention was recorded and did not affect results.** User overrides allowed concurrent work during the
   agent arm and during confirm. Every reported window is in the archived contention log. Greedy decoding is
   deterministic: the base screens were token-identical on 12 of 12 prompts under load and on a quiet machine.

**Next, as a separately registered milestone, not an extension of S3-P1:** an agent expresses a mathematical
weight intervention natively, it compiles exactly, the produced weights are verified independently, and the whole
derivation is kept in a reproducible model history.
