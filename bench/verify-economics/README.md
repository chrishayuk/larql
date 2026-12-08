# VERIFY-N block economics

Measure the same real token block at widths 1, 2, 4, and 8 and a fixed KV
depth. Separate physical block cost from prompt-lookup acceptance.

Status: the probe builds against the existing GPT-OSS VERIFY-N worktree;
analysis tests pass. No new GPU timing or on-device parity result has been
obtained for this probe. A peer-exclusivity handshake is still required.

## What the probe measures

- A serialized single-position control / verify block / single-position
  control, with three rounds and 256 repetitions per arm by default.
- Warmup before every arm: at least three batches of 16; their means must
  agree within 1%. At most 20 batches, then the bracket is void.
- Full-precision wall and GPU timestamps, plus truncate time. Both control
  wall time and GPU time must agree within 1%. Void brackets stay in the
  file and never enter the reported median.
- A separate stage profile after all unprofiled timings. Every profile
  contains exactly one width at exactly one depth. Its warmup is discarded.
- Greedy-ID agreement against sequential teacher forcing, including every
  rollback boundary, before timing and on every timed repetition.

The baseline uses `step()` without `begin_decode()`. Truncation discards
its prepared successor: this is **serialized API wall time**, not production
greedy throughput. The GPU ratio answers the physical block-cost question;
the wall ratio includes this scheduling difference. Neither is a measured
speculative speedup. Sampling drains GPU execution, so profiled times are
for attribution only.

The existing profiler puts routing, expert GEMVs, activations, and combine
in `ffn.routed`. This tool cannot yet separate them. It does distinguish
that total from attention projections/core/output, head, host residual,
and stage gaps. The report folds separately labelled single-row O-projection
and dense FFN projections into the equivalent block stages before comparing.

Repeated fixed-prefix replay also holds expert selections constant. Run
several real block locations and tasks; a single location cannot establish
general routed-expert economics. These are token-ID correctness gates, not
bitwise-logit gates or a cross-runtime model-fidelity claim.

## Build without changing the runtime checkout

The current main working checkout predates the public `LoweredSession`
API and routed rows. Select a checkout containing both, for example:

```sh
python3 bench/verify-economics/build.py \
  --runtime-root .claude/worktrees/gptoss-verify-n-0
```

The builder creates an isolated Cargo package under `.build/`, uses the
selected runtime's pinned toolchain, lockfile seed, and release profile,
and records its HEAD, dirty source digest, probe digest, and binary digest.
It refuses if sources change during the build. No runtime file is edited.
The build is offline; required dependencies must already be cached.

## Freeze a real fixture

Use IDs from the matching model/tokenizer, not retokenized text from a
different runtime. For the existing GPT-OSS JSON-edit capture:

```sh
python3 bench/verify-economics/fixture.py \
  --prompt-ids .claude/worktrees/gptoss-verify-n-0/results/gptoss-verify-n-3/tok_json_edit.txt \
  --greedy-log .claude/worktrees/gptoss-verify-n-0/results/gptoss-verify-n-3/timing/r1_json_edit_g1.txt \
  --output bench/verify-economics/results/fixtures/gptoss-json-edit.json
```

This freezes 427 IDs with a 256-token prompt boundary and records both
source hashes. The analogous `code_docstring` files yield 375 IDs with a
215-token prompt boundary. Both fixtures have been prepared locally under
`results/fixtures/`. That directory is ignored; preserve the source record
with any promoted measurement. The fixture writer refuses to overwrite.

Initial matrix: both tasks at depth 120 (a verify-8 ends at position 127),
128 (crossing into sliding-window truncation), and 256 (well beyond it),
with all four widths. Then repeat at each task's prompt boundary and other
continuation locations. Add Gemma with its own token IDs and the same
protocol before claiming cross-architecture behavior. A 512/2048-depth
extension needs a longer real fixture; the probe refuses short input and
does not manufacture depth by repeating text.

## Run after the GPU handshake

Follow [the repository measurement protocol](../prompts/README.md): full
charge, AC, quiet machine, and every peer session committed to keeping off
the GPU throughout the sweep. `--exclusive-note` records an actual handshake;
it is not a way to infer exclusivity from an idle process reading.

```sh
python3 bench/verify-economics/run.py \
  --container /Users/christopherhay/chris-models/gpt-oss-20b.nvfp4-head.vindex3 \
  --tokens bench/verify-economics/results/fixtures/gptoss-json-edit.json \
  --depth 256 \
  --output bench/verify-economics/results/gptoss-json-edit-d256 \
  --exclusive-note 'ACTUAL CONFIRMATION: who agreed and when'
```

The runner refuses stale binaries, ablations, and a power state other than
full AC. It preserves raw output, stderr, token IDs, inherited `LARQL_*`
controls, source/binary provenance, and power observations in a new results
directory. Power is observed at output boundaries, not continuously. The
container's path/stat and runtime-declared model identity are recorded;
these do not substitute for a full payload digest when publishing results.
`report.md` summarizes valid brackets and stage costs; `measurements.jsonl`
retains every sample. A failed/incomplete run produces no report.

To regenerate the report:

```sh
python3 bench/verify-economics/report.py results.jsonl --output report.md
```

The standalone report deliberately labels timings as diagnostics: it
cannot certify external power, quietness, or exclusivity from timestamps.

## Interpretation and the next decision

Use GPU block/step ratios to locate how physical cost scales with rows;
use stage tables to identify which class loses amortization. Compare
verify-1 with `step` to expose overhead introduced by the rows path itself.

Continue to use separate, bracketed **unprofiled production** greedy and
prompt-lookup runs for acceptance and total throughput. Report proposed,
accepted, advanced, and single-step counts, output-ID agreement, and the
whole decode interval. Do not multiply this replay's ratio by acceptance
from another prompt and present the result as an observed speedup.

The earlier saved `r5a_prof.txt` attributes 33.515 of 44.421 sampled ms/block
to `ffn.routed` (75.4%). That is historical evidence from an earlier arm,
not a new measurement of today's sorted default. It motivates the probe;
it does not replace the sweep.

## Validation

```sh
python3 -m unittest discover -s bench/verify-economics -p 'test_*.py' -v
cargo fmt --manifest-path bench/verify-economics/.build/Cargo.toml --check
cargo clippy --release --manifest-path bench/verify-economics/.build/Cargo.toml --no-deps -- -D warnings
```

The tests exercise falsified means, truncated candidates, warmup failures,
wall-stable/GPU-drifting controls, incomplete runs, stage-label alignment,
and fixture provenance inputs. No production kernel or dispatch policy
is changed by this instrument.
