# WSP-001 G2: structured weight-space ops, design (r3, FROZEN)

**Status: FROZEN 2026-11-07 as r3,** with amendment 1, before any implementation. Not implemented and not
run. The sha256 values are in `bench/wsp-001/g2/FREEZE.json`; a later change is a new revision, not an edit. Its parent is `docs/wsp-001-stage2.md` G2
and G3, whose criteria it does not change. Where a fact found since conflicts with the stage-2 wording, the
conflict is stated and put to review (§0.3).

**Re-review of r3:** "freezable after small edits, plus the §0.3 decisions". The edits are applied here: N1–N6
and the fault-5 carrier.

**User decisions (2026-11-07):** both §0.3 departures are approved, with one qualification: profiles, not chains.
They are recorded as `docs/wsp-001-stage2-amendment-1.md`.
- **Wherever this design says `round_chain`, read `numerics`.** The field is a versioned numerical profile
  (amendment A1) that fixes accumulation, intermediate precision, FMA, denormals and conversion, not only the
  final rounding. `"bf16_rne(f64)"` is `f64-seq-rne1/v1`, and `"bf16_rne(f32_rne(f64))"` is `f64-seq-rne2/v1`.
- **Fault 3 becomes 3a / 3b / 3c**, as in amendment A2. 3c is a control the verifier accepts. It is not a
  fault.

**History.**
- r1: the first draft.
- r2: answered the user's review (exact semantics, limits, composition, program vs corrections, a typed
  `ZERO COLUMNS`).
- r3: answers an independent review of r2: blocking B1–B2, should-fix S1–S8 and nits. The reviewer's experiments
  are in this session's scratchpad (`g2review/exp1–5.py`). The published-form measurements behind §0.1 are in
  `bench/wsp-001/g2/published_forms.json`.

## 0. Facts the design rests on

### 0.1 The three published forms, measured on 2026-11-07

Read as data (`allow_pickle=False`) from `lm_understand-logs` @ `4d09ba6d`, `exp8_math/runs/<run>/edit/`, against
the base snapshot `2fc06364`.

| run | published form | measured |
|---|---|---|
| **p50c** | `sparse`: flat indices plus BF16 bits; 130,188 entries over two `down_proj` [1024, 3584] | `u` not published. The original arithmetic was **f32 torch**: `writer = u @ w` (BLAS reduction order unknowable), masked, `w − α·outer(u, masked)`. It was submitted as f32 and cast to BF16 by the evaluation (stage-2 §"Arithmetic of the original"). |
| **p10c** | `lowrank` on 30 tensors (`out_proj`/`o_proj` [1024, 2048], `down_proj` [1024, 3584]): **rank 1**, `a` [rows, 1] and `b` [1, cols] **float64**, plus 320 fixups in all | `apply_edit.py`: `w = f64(base) + outer(a, b)` (product in f64), then **bf16(f32(w))** over the whole tensor, then absolute-bit fixups. **The double chain plus fixups reproduces the published hash for 30 of 30 tensors. The single chain plus the same fixups reproduces 0 of 30**; the chains differ on 672 elements. 0 fixups are no-ops under the double chain (7 would be under single). 86.5 M elements touched. |
| **p25c** | `sparse`: 262,144 entries = 1024 rows × 256 columns of `15.self_attn.o_proj`, every value `0x0000` | The 131,095 negative base entries become **+0**, not −0. Columns, not rows. |

### 0.2 Consequences

- **p50c's original arithmetic cannot be replayed bit for bit.** The source's BLAS reduction order is not
  specified anywhere. G2 therefore declares **its own** exact contract, and reports how far the result is from the
  published bits. It makes no claim to replicate the source's computation.
- **The rounding chain is per op.** p10c needs `bf16(f32(·))`. p50c and p25c are free to use `bf16(·)` from f64.
- **p10c is rank 1**, so "K factors in one op" is moot for the published data. The rule "one op = one rounding
  boundary" (§4) stands as the general contract.

### 0.3 A conflict with the stage-2 wording, for decision

- **The conflict.** Stage-2 G3.3 lists "`u` perturbed by 1 ulp" as a fault that must be rejected. On p50c's real
  data, perturbing any of 21 tested coordinates of `u` by 1 f64 ulp changes **0 output bytes**. The same holds for
  reversed reduction order, FMA in the reduction, and `α·(u·c)` instead of `(α·u)·c` (review B1).
- **The consequence.** A resealed patch with `u` ± 1 ulp is a different but legitimate patch with identical output.
  It is not a fault, and no byte-recomputing verifier can reject it.
- **Proposal.** Split the stage-2 fault into two faults the verifier *can* reject (§7):
  - the unsealed ±1 ulp patch is rejected by the **op digest**;
  - a perturbation **sized to change at least one output byte** (asserted before injection) is rejected by
    recomputation.
- **Arithmetic faults** (FMA, order, association, chain) are injected on crafted golden containers (§2), where
  they provably change bytes.
- **Decision needed:** whether this reading of G3.3 is accepted. It is a refinement of how the fault is
  realised, not a weaker gate.

**A second departure, also for decision: the rounding chain.**
- **What stage-2 says:** G2's arithmetic contract says "a single BF16 round-to-nearest-even at the end", and
  G1.1 describes p10c as "then BF16 RNE".
- **What the data shows:** p10c's published bits need `bf16(f32(·))` (§0.1); the single rounding reproduces 0 of
  30 tensors.
- **Proposal:** the rounding chain becomes a declared per-op field with two allowed values (§2). That is a
  correction of a stage-2 fact, not a loosening: the single rounding stays the only chain for `remove_direction`
  unless declared otherwise, and each op's chain is bound by its digest.

## 1. Three typed ops

Each op edits one BF16 2-D canonical tensor of the bound representation. Each op is **one rounding boundary**,
from BF16 bits to BF16 bits. All arithmetic is IEEE-754 binary64, with separate multiply and add.

### 1a. `remove_direction`: p50c, with `u` recovered from the published diff

```
w      = f64(W[:, S])                                           exact widening of the touched columns only
c[j]   = ((0 + u[0]*w[0,j]) + u[1]*w[1,j]) + … + u[R-1]*w[R-1,j]   per j ∈ S, sequential in r
w[r,j] = w[r,j] − ((alpha*u[r]) * c[j])                         per r, j ∈ S
W'[:,S] = round_chain(w);  W'[:, not S] = W[:, not S]  (bytes untouched)
W'[r,j] = bits for each fixup (r, j ∈ S)
```

`S` is required, non-empty, strictly increasing and below `cols`.

### 1b. `zero_columns`: p25c

`W'[:, S] = 0x0000` (+0, whatever the base sign). Every other byte is unchanged. There is no arithmetic, no
`round_chain` and **no fixups**: an op carrying any is malformed.

### 1c. `add_low_rank`: p10c's published form

```
w = f64(W) + Σ_k outer(a[:,k], b[k,:])     the whole tensor; f64 products; sequential in k
W' = round_chain(w);  then fixups (any element)
```

`a` is [rows, K] and `b` is [K, cols], both f64, with K = `rank` ≥ 1.

### Values that are refused (refused, never mapped)

- **Non-finite values:** a NaN or ±inf in any operand, any intermediate, `alpha`, or any fixup's bits.
- **Overflow:** defined on the **final** BF16 result of each chain. Under the double chain, a value can be finite
  in f64 and still overflow at the f32 step; that is overflow.
- **`embed_tokens`:** it doubles as the tied output head. An op on it would silently edit the head too, so it is
  refused in G2.

## 2. Exact execution semantics and their enforcement

**`round_chain`** takes one of two values; anything else is refused:
- `"bf16_rne(f64)"`;
- `"bf16_rne(f32_rne(f64))"`.

The patch's existing global `rounding` field is renamed per op to `round_chain`. `weight_delta` keeps its own,
`"bf16-rne-of-exact-sum"`, unchanged.

**Where the arithmetic may run:**
- **CPU scalar or column-vectorised code only.** BLAS, Accelerate, `dot`, `@`, `einsum`, iterator `sum()`,
  `mul_add` and Metal are forbidden. Metal compiles with fast-math by default, which contracts to FMA.
- **Rust does not contract `a*b + c` to FMA** (reviewer confirmed).
- **SIMD may vectorise across `j`, never across `r`.**

**Floating-point environment.** Both implementations run flush-to-zero and denormals-are-zero canaries at
start, on **runtime values**: in Rust, through `std::hint::black_box`, because a constant expression is folded at
compile time and could never fire. The canaries are:
- f64 `MIN_POSITIVE / 2` is nonzero (FTZ);
- an f64 subnormal × 1.0 is unchanged (DAZ);
- the same two in **f32**, where the double chain's f32 step makes them matter.

A library loaded into the process could otherwise enable FTZ or DAZ silently.

**The verifier (numpy):**
- it asserts every operand and intermediate is `float64` (under NEP 50, `6.0 * np.float32(x)` stays float32);
- it uses elementwise `*` and `+` only;
- it uses its own f64→f32 step (numpy's casting matched exact RNE in the reviewer's tests, 0 mismatches in
  3,000 subnormal casts);
- it uses its own frexp-based BF16 RNE.

It does **not** reuse `st_numpy.bf16_bits`, which maps sNaN to inf and `0xFFFFFFFF` to +0 through a carry.

**Golden vectors.** Their expected bits come from a third formulation: a pure-Python scalar loop, with
`Fraction`-exact rounding. Each case is built so that the wrong semantics changes bytes:
1. **FMA:** `fma(a, b, c) ≠ a*b + c`.
2. **Reduction order:** a cancellation where forward, reverse and pairwise sums differ in the final BF16.
3. **Association:** `(α·u)·c` against `α·(u·c)` differing after rounding.
4. **BF16 ties:** both parities.
5. **Double-rounding traps:** for example 1 + 2⁻⁸ + 2⁻³⁰, under each chain.
6. **Signed zero, synthesised** (no base tensor contains ±0 or subnormals; reviewer exp4):
   - (−0) + (+0) = +0;
   - x − x = +0;
   - a tiny negative rounding to `0x8000`;
   - `zero_columns` over negative entries giving `0x0000`.
7. **Subnormals, synthesised:** in f64, at the f32 step and in BF16.
8. **Refusals:** NaN, inf and overflow at each chain's final result.

LARQL's tests and the verifier are both run against these vectors.

## 3. Resource limits, with the phase at which each is checked

| phase | check |
|---|---|
| **before parsing** | `.vlp` file size ≤ 128 MiB |
| **after parsing, before the container is opened** | ops ≤ 64; operand bytes (`u`, `a`, `b`, `S`, fixups, decoded) ≤ 64 MiB; shapes are self-consistent against the op's **declared `shape: [rows, cols]`** (§6, covered by the digest): `len(u)` = rows, `a` is rows × K, `b` is K × cols, `rank` = K ≥ 1, `S` non-empty and strictly increasing, fixups sorted by (row, col) with no duplicates, `alpha` and every fixup's bits finite; `round_chain` one of the two values |
| **after reading the container's segment header (no payload)** | the tensor exists in the bound representation, is BF16 and 2-D, and its shape equals the declared `shape`; `S` < cols; fixups in range and in the op's touched set; **touched elements per op ≤ 2²⁴** (16.8 M: one `[1024, 3584]` tensor is 3.67 M); **touched elements per patch ≤ 2²⁷** (p10c touches 86.5 M); **f64 multiply-adds per patch ≤ 2²⁹**; at most one op per tensor (§4) |
| **after reading the tensor bytes** | the tensor's bytes hash to the op's `input_sha256`; after computing, to its `output_sha256`, or nothing is written |

**Peak working memory** is one op's touched region in f64, at most 2²⁴ × 8 B = **128 MiB**. That replaces r2's
wrong 29 MB figure; the reviewer's 1 GiB case, an op on `embed_tokens`, is refused anyway.

`weight_delta` keeps its 2¹⁸ cap, unchanged. p25c's enumerated form is exactly 262,144 = 2¹⁸ and fits.

## 4. Composition

**Ordered:**
- the `operations` array is the order;
- each op declares `input_sha256` and `output_sha256` for its tensor;
- the ledger records both.

**In G2, at most one structured op per tensor.**
- A second op on the same tensor is **refused**, as is mixing `weight_delta` with a structured op on one
  tensor.
- So `input_sha256` is always the base tensor's hash, and ops on different tensors are independent.
- This matches:
  - Stage-2 invariant 2: composition is Stage 3;
  - today's `DuplicateTensor` refusal (`apply.rs`) and the ledger's "tensor twice" defect;
  - none of p50c, p25c or p10c needs more.

**The contract that same-tensor chaining will have to meet later** (Stage 3 or a merge feature), fixed now so
nothing built in G2 contradicts it:
- op *k* on tensor *T* starts from op *k−1*'s BF16 output on *T*;
- its `input_sha256` must equal that op's `output_sha256`;
- each op is its own rounding boundary;
- anything the source accumulates before one rounding is one op.

G2 implements the refusal, not the chaining.

## 5. What G2 reports: the program and its corrections separately

**Per tensor:**
- **(i) Plausibility:**
  - the rank-1 fit residual;
  - how stable `u` is across fitting choices, by |cos| between fits;
  - the fitted α against the published 6.
- **(ii) The uncorrected program against the published bits:**
  - the count and fraction of differing elements;
  - their ulp histogram.

  **Ulp distance** is the integer distance between the BF16 bit patterns on a monotone integer line:
  - reinterpret the 16 bits as **int16**;
  - for negative values, apply `^ 0x7FFF`;
  - take the absolute difference.

  It is defined across zero and across a change of sign, and +0 and −0 are at distance 1. Read as uint16
  instead, the mapping is not monotone (independent review, exp7).
- **(iii) The fixup count and fraction:** this is the headline number, beside the patch size.
- **The outcome reached:**
  - p50c: on the G1 evidence, it is expected to **fail "mathematical equivalence within BF16 rounding"**, with a
    worst case of 2,336 ulp. It reaches **byte equivalence through corrections only**.
  - The report says so in those words. It describes the result as "removal along a recovered direction plus N
    exact corrections". It never says "the original program recovered".

**α stored.** The op stores the **published α = 6 exactly**, and `u` is fitted with α fixed at 6. G1 found the
same fixup count with α fitted (6.00025) and with α fixed. The fitted α is reported under (i).

**Recoveries.**
- r2's "f32 arithmetic chain" recovery **is dropped**. The ops' arithmetic is f64 by contract, and the source's
  f32 BLAS order is unknowable (§0.2).
- A recovery that fits `u` to the published bits' rounding intervals may be tried. Any fixup reduction from it
  is labelled **"fitted to the published result"**, not "a better recovery of the program".

**The consequence for G4.** With fixups, G2's output bytes equal G1's. So G4, and G4-E, measure the behaviour of
the **published** weights. They do not measure the behaviour of the uncorrected recovered program. That is
stated in G2's report and in G4's.

**p10c** is expected to reproduce the source's own 320 fixups exactly under the double chain. Its factors are
published, not recovered, so this is a check of the op, not a recovery.

## 6. The op form, the digest and the ledger

**The op:**

```
{ "op": "remove_direction" | "zero_columns" | "add_low_rank",
  "contract": "<op>/v1", "round_chain": … (absent for zero_columns),
  "source": { model, index_sha256, representation, payload_sha256 },        // as weight_delta
  "tensor": "…", "shape": [rows, cols], "input_sha256": "…", "output_sha256": "…",
  "operands": { remove_direction: u_f64 (b64 LE), alpha_f64_bits, columns
              | zero_columns: columns
              | add_low_rank: rank, a_f64 (b64 LE, row-major rows×K), b_f64 (b64 LE, row-major K×cols) },
  "fixups": [ [row, col, bits], … ]  (sorted, unique),
  "digest": "…" }
```

**The digest** is sha256 over a canonical text, following `weight_delta`'s pattern:
- the domain `<op>/v1`, and the `contract` string;
- the source binding;
- the tensor, its declared `shape`, `round_chain`, `rank` (for `add_low_rank`), and input and output hashes;
- **the sha256 of each decoded operand's raw little-endian bytes**, not of its base64 text;
- `alpha` as hex bits;
- `columns` as a decimal list;
- the fixups as sorted `row,col,bits` lines.

There is no `report` field in the op. Reports belong to the ledger and to G2's results, computed from bytes and
never declared.

**Ledger `weight-patches/v3`.** v2 cannot carry structured ops: it has one global `rounding`, and it enumerates
every element, which for p10c would be 86 M entries. v3 records:
- the source, as v2 does;
- per op: type, contract, `round_chain`, op digest, the operand digests, tensor, input and output sha256, touched
  count and fixup count;
- the result digests.

**What changes in the readers:**
- `check_ledger` for a structured op checks that the output hash equals the container's tensor bytes and that the
  chain is consistent.
- **v2 readers refuse v3.**
- **v3 readers still read v1 and v2.**

**LQL binds large operands by file and hash**, for example
`REMOVE DIRECTION FROM "15.mlp.down_proj.weight" ALONG "u15.f64" SHA256 "…" SCALE 6 COLUMNS "s15.json" SHA256 "…"
FIXUPS "f15.json" SHA256 "…"`. A file whose hash differs is refused. The exact syntax is decided at
implementation; binding by hash is the contract.

## 7. The independent verifier (G3)

**Implementation.** It lives in `transformer-verifiers/dev/wsp001/`. It uses numpy and the standard library, and
imports nothing from LARQL or any writer.

**Its inputs:**
- base safetensors;
- `.vlp`;
- the container;
- **the pinned base container identity:** the G0 `index_sha256` and the canonical payload digest.

**It checks:**
1. each op's digest, recomputed by the verifier;
2. the binding, against the pinned identity;
3. all structural limits and shapes;
4. each op's output, recomputed (§2) and compared with the container bytes;
5. **every other tensor of the container, byte-compared with base;**
6. **when reproducing a published edit,** each op's `output_sha256`, and the recomputed bytes, equal the
   published manifest's `edited_sha256`.

Item 5 means "an untouched tensor modified" is caught (review S4). Item 6 is the only check that catches a
faulty patch that was **resealed and then compiled honestly**: the patch and the container then agree with each
other, so recomputation alone passes. G1's F1 and F4 showed this case.

**Out of scope:** re-derived Q8_0 packs. G1.3's scoped Q8 evidence and D18 cover them.

**Faults (G3.3), at least 15.** Each must be rejected. Each states its detector, and each asserts its
precondition before injection: an output-changing fault must change at least one byte, and a structural fault
must leave the op otherwise valid.

**Injection sites:**
- **P:** the patch only, unsealed. The container is honest.
- **C:** the container's bytes only. The patch is honest.
- **R:** the patch is changed, resealed, and the container compiled honestly from it.

| # | fault | carrier | site | detector |
|---|---|---|---|---|
| 1 | wrong column in `S` | p50c | R | published `edited_sha256` (check 6) |
| 2 | sign of α flipped | p50c | R | check 6 |
| 3a | `u` ± 1 ulp, unsealed | p50c | P | digest |
| 3b | `u` perturbed, sized to change at least one output byte, resealed | p50c | R | check 6 |
| 4 | wrong `round_chain` | p10c (665 bytes change after fixups; 7 fixups become no-ops) | R | check 6, and the no-op structural check |
| 5 | f32 accumulation | p50c L15. Only **2–3 bytes survive the fixups** (review exp7); with the α = 6 refit the count may reach 0, so the precondition is measured on post-fixup bytes, with a **golden fallback** carrier if it is 0 | C | recompute |
| 6 | bound to the wrong base container | p50c | P | binding / pinned identity |
| 7 | fixup at a wrong index | p50c | C | recompute |
| 8 | an untouched tensor modified | p50c | C | full byte compare |
| 9 | output hash forged to match | p50c | P + C | recompute |
| 10 | fixup outside the touched set | p50c | P | structural |
| 11 | a no-op fixup | p10c | P | structural, under the declared chain |
| 12 | FMA in the reduction | golden | C | recompute |
| 13 | reversed reduction order | golden | C | recompute |
| 14 | `α·(u·c)` association | golden | C | recompute |
| 15 | `S` unsorted or duplicated | p50c | P | structural |
| 16 | a fixup on `zero_columns` | p25c | P | structural |
| 17 | `zero_columns` writing −0 | p25c (131,095 bytes change) | C | recompute |
| 18 | over a resource limit | synthetic | P | structural |
| 19 | a second op on the same tensor | p50c | P | structural |
| 20 | an op on `embed_tokens` | synthetic | P | structural |

**G3.4 revert:** the source container is never modified. It is still shown, by bit-identical logits in a fresh
process against G0's base run.

## 8. Implementation order once approved (not started)

1. **The facts:** commit `bench/wsp-001/g2/published_forms.json` (§0.1).
2. **The golden vectors**, from the third formulation (§2).
3. **The three ops in `weight_patch`:** phased checks, ledger v3, LARQL unit and mutation tests against the golden
   vectors.
4. **The `.vlp` and LQL surface**, with binding by hash.
5. **The p50c structured patch** from the G1 recovery, with α fixed at 6, and the §5 report. Then the p10c import
   (it must reproduce 320 fixups) and the p25c import.
6. **The G3 verifier and faults 1–20.**

Each step goes through the repository's CI gates and a PR, with an independent review before merge.
