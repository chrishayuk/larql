# WSP-001 S3-P1 executor qualification PQ-1: results

The protocol is `docs/wsp-001-s3p1-prodqual.md`, frozen before any `production` run. It was re-frozen once,
before any run, for a path-expansion bug in the freeze check; the reason and the superseded hash are in FREEZE.json.
The evidence is in `bench/wsp-001/s3p1-prodqual/`.

## Verdict: **EXPLORATORY-CLASS**

LARQL's `production` CPU backend, against G0.6's HF fp32 references (8 prompts × 256 greedy tokens; C-1's rule,
τ = 0.00113):

| arm | identical over 256 tokens | diverging (first divergence at token, HF margin there) |
|---|---|---|
| base | 6 of 8 | B.math0 at 53 (0.0088); B.code at 139 (0.0372) |
| edited | 3 of 8 | A.math0 at 172 (0.0016); B.math0 at 121 (0.0169); B.math1 at 96 (0.0074); B.prose at 33 (0.0094); B.code at 187 (0.0142) |

- **Where it diverges.** The HF margins at the divergences range from 0.0016 to 0.037, that is from 1.4× to about
  33× τ. These are low-confidence steps, but not all are near-ties: B.code's 0.037 on base is materially larger
  than τ. All are above τ, so under the frozen rule `production` is **not** parity-class. Its arithmetic is not the reference's: it decodes
  BF16 to f32 and uses BLAS matmuls.
- **Edit visibility:** passed. `production` runs the edited container differently from the base.

## Consequence for S3-P1 (as pre-declared)

- `production` may run the pilot's exploration tier.
- Every pilot number is labelled "LARQL production backend (PQ-1: exploratory-class; greedy streams diverge from
  the HF reference at low-confidence steps, 7 of 16 within 256 tokens)".
- No pilot number is described as reference-equivalent.
- Because `production`'s greedy streams diverge from the reference at low-confidence steps, a pilot effect must be
  judged across prompts, never from one stream.
- A frozen candidate's held-out result also gets the pre-declared reference-backend sanity check.
- A significant pilot result is reported as **production-backend evidence** until it is reproduced on the
  qualified CPU reference. It is never presented as reference-equivalent.

## Not established

- Parity at the pilot's longer lengths.
- Sampling.
- Any GPU backend.
