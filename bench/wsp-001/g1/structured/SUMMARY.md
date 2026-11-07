# G1 reconnaissance (2026-11-07), not a gate result

Inputs: lm_understand-logs @4d09ba6d exp8_math (edit.npz e92a92aa…, manifest 83185c1d…, apply_edit.py d2b627a6…,
st_numpy.py 3c4e532f…) in ../g05/source_pinned; base = c1 snapshot; edited = g05/edited.

## Exact reproduction (recon.py, own code; apply_edit.py NOT run, needs permission)
- base + edit.npz -> sha256 == manifest edited_sha256 for L15 and L19, and == the published checkpoint bytes.
- LARQL delta form RNE_bf16(old + f32 delta): expresses 130,188 / 130,188 targets
  (delta = f32(new - old); exact in f32 for all but 1 entry/tensor, those still round to target).
- sign changes: 10,949 (L15), 8,350 (L19).
- Blockers in LARQL: MAX_PATCH_ELEMENTS 4096; COMPILE refuses >1 tensor (MoreThanOneTensor);
  AlreadyPatched forbids stacking (Stage-2 invariant 2 keeps it).

## Structured recovery (recover.py/recover3.py), G2 (i)-(iii) preview
- S from the diff == published selected_neurons (64 cols each).
- Δ_S rank-1: σ2/σ1 = 5.6e-4 (L15), 6.4e-4 (L19); rank-1 residual 0.23% / 0.29%.
- α: SVD+LS 6.00032 / 6.00017; joint (u, α) Gauss-Newton 6.00025 / 5.99986; joint u vs SVD u cos 0.99999999.
- |cos(u15, u19)| = 0.849: per-layer directions, not one shared u.
- Re-application (f64, one RNE; f32 torch-style gives the same counts):
  L15 5,923-5,928 differing (9.04% of 65,536 touched), L19 6,048-6,161 (9.2-9.4%); 0 outside S;
  83% of differing exactly 1 published-ulp, ~90% <= 2 ulp; max 982-3,472 ulp (near-zero entries).
- Byte equivalence would need a correction list of ~12,000 entries (vs 130,188 enumerated).
- Stable across SVD / constrained joint fit / alpha fixed vs fitted: the ~9% is a floor, not a fitting artifact.
- recover2.py's 'constrained' Gauss-Newton rows are WRONG (bad hand-derived normal equations, residual 0.91); superseded by recover3.py. Its u files were deleted.
