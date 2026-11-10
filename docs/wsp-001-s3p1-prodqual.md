# WSP-001 S3-P1 executor qualification: LARQL `production` CPU backend (PQ-1)

**This record is frozen before any `production` run.** The sha256 values are in
`bench/wsp-001/s3p1-prodqual/FREEZE.json`.

## Why

The Stage 3 pilot (S3-P1) measures candidates on LARQL's `production` CPU backend. It runs at about 25 tok/s,
against about 1.6 for the `reference` backend. G0's parity evidence (G0.4, G0.6, G1.4) is for the **reference
backend only**, and none of it transfers to `production`. This qualification measures what `production` does
against the same references, so that every pilot number can be labelled with known fidelity.

## Design (it reuses G0.6's frozen references; no new HF run)

- **Prompts:** the 8 greedy prompts of C-1 sets A and B, as in G0.6. Set C is not used.
- **References:** G0.6's committed HF fp32 greedy streams at 256 tokens, with per-step top-1 − top-2 margins:
  - `~/chris-models/wsp001/g06/hf_base.json`;
  - `~/chris-models/wsp001/g06/hf_edited.json`.

  Their sha256 values are recorded in FREEZE.
- **Arms:** `larql vindex3 exec --backend production --tokens <ids> --generate 256`, run with:
  - the pinned binary `a981a726…`;
  - G0.6's base and edited containers, the same identities as G0.6.
- **Comparison:** C-1's `greedy_agreement` with τ from C-1, unchanged. This is the same rule G0.6 used.

## Verdict classes (fixed now)

- **PARITY-CLASS:** all 16 streams (8 prompts × base and edited) are identical over 256 tokens, or each first
  divergence is at a step where HF's margin is below τ.
- **EXPLORATORY-CLASS:** anything else. For each prompt, the record reports:
  - the first divergence;
  - HF's margin there;
  - the matched-prefix length.

  `production` may still run the pilot's exploration tier, but every number is labelled "production backend,
  diverges from the reference at …", and no number from it is described as reference-equivalent.
- **Edit visibility (a sanity check, not a gate):** `production`'s base and edited streams must differ on at
  least one prompt. Failing this would mean the edited container is not being run.

## What it does not establish

- Parity at the pilot's 1,024-token lengths. Only 256 tokens are compared against a reference.
- Anything about sampling, or about any GPU backend.
- That the pilot's calibration or held-out prompts behave like C-1's prompts.
