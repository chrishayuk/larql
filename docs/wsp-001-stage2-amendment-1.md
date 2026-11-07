# WSP-001 Stage 2, amendment 1: versioned numerical profiles for structured ops

**Status: FROZEN 2026-11-07,** before any G2 implementation. Approved by the user and independently reviewed;
the sha256 is in `bench/wsp-001/g2/FREEZE.json`. It amends `docs/wsp-001-stage2.md` **G1.1** (p10c's rounding), **G2** (the
arithmetic contract) and **G3** (fault 3). **The original text is preserved below and is not edited in place.**

Independent review (2026-11-07): "freezable after six small edits". They are applied here.

## What the frozen stage-2 text says

> **The arithmetic contract** is part of the patch and checked by the verifier:
> - Operands are stored at their declared precision, `u` as f32 or f64.
> - The computation is done in f64: `w64 = f64(bf16 base)`, `c = uᵀ w64[:, S]`, `w64[:, S] −= α · u cᵀ`.
> - A single BF16 round-to-nearest-even at the end.
> - Reduction order is declared, sequential over rows.
> - The patch records the base and result sha256 values for each tensor.

And G1.1: "p10c imports in its published form: rank-1 factors in f64, applied one rank at a time, then BF16
round-to-nearest-even, then fixups."

G3.3 lists "`u` perturbed by 1 ulp" among faults that "must be rejected".

## Why it changes (evidence, not preference)

1. **p10c's published bits need a double rounding.** The published `apply_edit.py` computes in f64, then
   `bf16(f32(w))`.
   - With the 320 published fixups, this reproduces 30 of 30 tensors.
   - The single rounding the stage-2 text prescribes reproduces **0 of 30**; the two differ on 672 elements.
   - Source: `bench/wsp-001/g2/published_forms.json`, discovery log D22.
2. **Rounding is not the whole of the arithmetic.**
   - p50c's original was computed in **f32 torch**, with a BLAS reduction of unknowable order, then cast to BF16.
   - Computing in f64 and rounding `f64 → f32 → BF16` is **not** equivalent to computing the intermediates in
     f32.
   - So a contract that names only the final rounding cannot say which arithmetic a patch means.
3. **Some faults change no byte at real scale.**
   - On p50c, a ±1 f64 ulp change to `u` changes 0 output bytes (independent review of G2 r2).
   - So does reversing the reduction order, using FMA in the reduction, or changing the association.
   - A verifier that recomputes bytes cannot reject what changes no byte.

## The amended rule

### A1. Every structured op names a versioned numerical profile

An op's `numerics` field names one profile by id and version. A profile fixes **every** numerical choice: a
verifier implements it from this table alone, without guessing. A reader that does not know the profile id
refuses.

| field | applies to | `f64-seq-rne1/v1` | `f64-seq-rne2/v1` | `f32-seq-rne1/v1` |
|---|---|---|---|---|
| widening of base BF16 | all arithmetic ops | exact, to f64 | exact, to f64 | exact, to f32 |
| operand precision | all arithmetic ops | f64 (`u`, `a`, `b`, `α`) | f64 | f32 (stored as f32 bits) |
| products and subtractions | all arithmetic ops | f64, each rounded RNE | f64, each rounded RNE | f32, each rounded RNE |
| fused multiply-add | all arithmetic ops | forbidden | forbidden | forbidden |
| reduction `c[j] = Σ_r u[r]·w[r,j]` | `remove_direction` only | sequential in `r`, accumulator starts at `+0.0`, one per `j` | same | same |
| update association | `remove_direction` only | `w − ((α·u[r])·c[j])` | same | same |
| low-rank sum | `add_low_rank` only | `w ← w + a[r,k]·b[k,j]`, sequential in `k`, starting from the widened `w` (not from +0) | same | same |
| subnormals | all arithmetic ops | IEEE gradual underflow. FTZ/DAZ forbidden, checked by runtime canaries **in f64 and f32** on runtime values (`std::hint::black_box` in Rust; a constant expression is folded at compile time) | same | same |
| conversion to BF16 | all arithmetic ops | `bf16_rne(x64)` | `bf16_rne(f32_rne(x64))` | `bf16_rne(x32)` |
| signed zero | all ops | preserved (`-0.0 → 0x8000`); `zero_columns` writes `0x0000` | same | same |
| non-finite / overflow | all arithmetic ops | **refuse on any operand, any intermediate, or the final value** (overflow judged on the final BF16 result of the chain) | same | same |
| dtype discipline (verifier) | all arithmetic ops | numpy ≥ 2 (NEP 50) required, **and** every operand and intermediate asserted `float64` | same as rne1 | numpy ≥ 2 required, every operand and intermediate asserted `float32` |
| the op declares | all ops | `input_sha256`, `output_sha256` | same | same |

`zero_columns` has no arithmetic and no profile.

**Which profile each published form uses:**
- **`f64-seq-rne2/v1`** is exactly the published `apply_edit.py`'s low-rank path. p10c imports under it.
- **`f64-seq-rne1/v1`** is the stage-2 text's original contract, **made precise**. The original text did not fix
  association, the accumulator's starting value, FMA or signed zero; this profile fixes them. p50c's structured
  op uses it. **p50c's G2 outcome is judged only under this profile.**
- **`f32-seq-rne1/v1`** is the closest *specifiable* relative of p50c's original f32 arithmetic.
  - It is **not** the source's arithmetic: the source's BLAS reduction order is unknowable.
  - It is **report-only** for p50c. G2 may report p50c's fixup count under it as a labelled alternative. That
    count never decides G2's outcome, and is never presented as replaying the source.

**Profiles are versioned.** A change to any field is a new version, never a reinterpretation. The digest covers
the profile id.

### A2. G3.3 fault 3 becomes three cases

| case | what | expected |
|---|---|---|
| **3a** | `u` changed, the op digest **not** resealed | **reject**: integrity, by the digest |
| **3b** | `u` changed enough that at least one output byte changes (asserted before injection), resealed | **reject**: against the independently pinned expected output (the published `edited_sha256`) |
| **3c** (control, not a fault) | `u` changed by an amount that changes **no** output byte, resealed | **accept**, as a different valid program producing the same weights, unless the original op digest is externally required |

- **3c is kept as a control** and recorded as accepted. It is not counted among the ≥ 15 faults.
- **Three identities.** 3c makes them visible:
  - **program identity:** the op digest;
  - **tensor identity:** the output sha256;
  - **behavioural identity:** what G4 measures.

  These are separate. Two programs can differ and produce identical tensors.
- A context that requires one specific program, such as "this exact published instruction", pins the op digest
  externally. The verifier then rejects 3c by the digest. That is a policy of the caller, not of the numerics.

**G2 and G3 are such a context (closing a loophole the review found).**
- **The loophole.** For an op with fixups, *any* `u`, even `u = 0`, together with a recomputed fixup list
  reproduces the published bytes. That is formally a 3c case. Bytes and the published hash alone would then
  certify nothing about the claimed "recovered direction plus N corrections".
- **The fix.** G2's report **records the op digest of the `.vlp` it claims**, and G3 verifies exactly that
  `.vlp` with the digest pinned. In the G2/G3 context, 3c is therefore **rejected by the pin**. It is accepted
  only as the stated control, outside that pin.
- The G2 report states each op's fixup fraction (design §5). A degenerate program, such as `u = 0` with every
  touched element as a fixup, is visible as a 100% correction fraction, never hidden behind a matching hash.

**The scope of 3b.** 3b is rejected because the expected output is anchored **independently**: the published
`edited_sha256`, or another pinned expected output. Without such an anchor, as for a Stage 3 edit an agent has
discovered, a resealed and honestly recompiled 3b patch is self-consistent and would be accepted. That case
needs its own anchor, defined at Stage 3's freeze.

## What does not change

- **The unchanged criteria:**
  - G2's three reports (i)–(iii) and its two outcomes;
  - G3.1, G3.2 and G3.4;
  - G3.3's "at least 15 faults, each rejected";
  - G4.
- **The profile id is new; the arithmetic is the original, made precise.** `f64-seq-rne1/v1` keeps the original
  contract's f64 computation, sequential rows and single BF16 RNE. It adds the choices the original left open:
  association, the accumulator's start, no FMA, signed zero and refusals.
