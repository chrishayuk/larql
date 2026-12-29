# Verifier protocol `larql-verify-contract/1`

**Class: CURRENT.** What a program must do to answer LQL's `VERIFY REPRESENTATION`.

LQL does not evaluate contracts. A check written in LARQL would be LARQL marking its own work, so the measurement belongs to a
separate program, with no LARQL code in it. LQL runs that program, checks that its answer is well formed and about the question
asked, and renders it.

**LQL trusts the verifier it finds.** It validates the structure of the answer and what the answer is bound to, not whether the
measurement is true. The identity it prints, including any code digest, is what the verifier reports about itself, so it doesn't
authenticate the verifier. Replacing the executable can make a contract appear satisfied without any change to the model. See
[independence.md](independence.md#the-verifier-is-not-authenticated).

## Configuration

The first of these that applies names the verifier:

1. `Session::set_verifier`, for an embedding program;
2. the `LARQL_VERIFIER` environment variable;
3. `larql-verifier` on `PATH`, absolute entries only;
4. `verifier/.venv/bin/larql-verifier` in a directory above the running `larql` binary, which is where a checkout's verifier is
   installed. The current directory isn't searched, so that a statement can't run a program from wherever it happens to be run.

If none applies, the statement refuses. Setting the first or second to an empty value turns discovery off, and the statement
refuses: an explicitly disabled verifier never falls through to a later choice.

## Invocation

```text
<verifier> contract --contract <id> --container <dir> --source <dir>
```

`<dir>` values are canonical absolute paths, and LQL checks that they exist before running anything. The verifier runs directly,
with no shell. Stdin is closed. It has one hour, after which it is killed and the statement fails.

The verifier must not modify the container or the source: the statement is read-only.

## Exit status

| Exit | Meaning |
|---|---|
| 0 | The verifier reached an answer, including `violated` and `could_not_evaluate` |
| anything else | The verifier itself failed. The statement fails, showing the end of its stderr |

## Answer

Exactly one JSON object on stdout, and nothing else there. Diagnostics go to stderr.

```json
{
  "schema": "larql-verify-contract/1",
  "contract": "Q8_0_T2",
  "contract_statement": "every element of every Q8_0 tensor is within the T2 reconstruction bound of its source value",
  "evidence_kind": "numerical_measurement",
  "status": "violated",
  "violations": 7,
  "container": {"path": "/models/m-q8_0.vindex3", "sha256": "7309e605..."},
  "source": {"path": "/models/m-source", "identity": "9 files match pinned SHA-256 hashes"},
  "measurements": [{"name": "elements over T2", "value": "7"}],
  "offending": [{"name": "model.layers.0.self_attn.q_proj.weight", "violations": 7, "detail": "1 block"}],
  "reasons": [],
  "verifier": {"name": "example", "version": "1"},
  "report_sha256": "06fb2586..."
}
```

| Field | Required | Meaning |
|---|---|---|
| `schema` | yes | Exactly `larql-verify-contract/1` |
| `contract` | yes | The `--contract` value, unchanged |
| `contract_statement` | no | The property, in words |
| `evidence_kind` | yes | Exactly `numerical_measurement`. This version accepts no other kind of evidence |
| `status` | yes | `satisfied`, `violated` or `could_not_evaluate` |
| `violations` | yes | How many elements, or other units the contract counts, break it |
| `container.path`, `source.path` | yes | The `--container` and `--source` values, unchanged |
| `container.sha256` | yes, may be null | A digest of what was measured. The definition is the verifier's |
| `source.identity` | yes, may be null | How the source was identified |
| `measurements` | no | Name and value pairs, both strings, shown in order |
| `offending` | no | What broke the contract, worst first. Only the first 10 are shown |
| `reasons` | no | Why it could not be evaluated |
| `verifier` | yes | An object naming the verifier. Its members are shown as given |
| `report_sha256` | no | A digest of the full report, if the verifier has one |

Unknown fields are ignored.

## What makes an answer acceptable

LQL refuses the answer, and the statement fails, if any of these hold:

- it isn't valid JSON or lacks a required field;
- `schema` or `evidence_kind` isn't the exact value above;
- `contract`, `container.path` or `source.path` differs from what was asked;
- `status` is `satisfied` with `violations` other than 0, or with anything in `offending`;
- `status` is `violated` with `violations` of 0, or with `offending` not summing to `violations`;
- `status` is `could_not_evaluate` with no `reasons`;
- `status` is anything else.

A contract the verifier doesn't know is `could_not_evaluate`, as is any case where the result would be vacuous, such as a contract
about Q8_0 tensors on a container with none. **A verifier must never report `satisfied` for something it did not measure.**

## What the statement does

| Answer | Statement |
|---|---|
| `satisfied` | Returns the report |
| `violated` | Returns the report. A violation is an answer, not a failure |
| `could_not_evaluate` | Fails, with the reasons |
| The verifier fails, or the answer is refused | Fails |

## Operator contracts: `larql-verify-operator/1`

The same arrangement, for one recorded call of a computation rather than one container. The verifier reads a witness (`larql-gemv-witness/1`) and doesn't run anything.

```text
<verifier> operator --contract <id> --operator <tensor> --witness <witness.json> --container <dir>
```

The exit status, stdout and the rules for an acceptable answer are as above, with these differences:

| Field | Meaning |
|---|---|
| `schema` | Exactly `larql-verify-operator/1` |
| `operator` | The `--operator` value, unchanged |
| `witness.path` | The `--witness` value, unchanged |
| `witness.sha256` | A digest of the witness's manifest |
| `witness.basis` | Exactly `engine_reported` |
| `witness.reported` | What the witness says about its own run: reported, not established. This includes the path it says it ran against, which isn't checked: only the bytes are compared |
| `report_sha256` | Covers the contract, operator, object, the witness and container digests, the streams' digests and the result, not the verifier's code digest |

There's no `source`: the reference for these contracts is exact arithmetic on the container's own bytes.

**Before judging anything, the verifier checks** the witness's schema, kernel, activation, execution arm and representation, read as strict JSON; that it holds exactly one record for this operator; each stream's name, length and digest, read only from a regular file in the witness's directory, never through a symlink; and that the container, read by the validating reader with no warnings and no symlinks, holds exactly one Q8_0 tensor of that name and shape with the same bytes. A record that names its `object` is held to that object, and the answer reports the object judged. A witness that records `container_index_sha256` is held to it. If any of those fails, the answer is `could_not_evaluate`, because there's nothing to judge. The container is hashed again afterwards, and a change during the evaluation is also `could_not_evaluate`.

**What tying a witness to a container means.** The bytes are that tensor's in a container that agrees with itself when read. Nothing here ties those bytes to a source checkpoint, which is `Q8_0_T2`'s job, and a container changed and changed back between the two digests wouldn't be noticed.

| Contract | What it measures | What `violated` means |
|---|---|---|
| `Q8_0_GEMV_SEQ` | The recorded output equals a declared sequential binary32 program, bit for bit | This recorded output isn't that program's. That could be the kernel or a fault in the recording: for example, swapped `x` and `y` on a square tensor can't be told apart. **It doesn't mean less accurate:** a more accurate kernel violates this too |
| `Q8_0_GEMV_B1` | The recorded output is within `\|y − y*\| ≤ γ_k·S + k·2⁻¹⁵⁰·(1 + γ_k)` of exact arithmetic, with `u = 2⁻²⁴`, `γ_k = k·u/(1 − k·u)` and `S = Σ\|w·x\|` | The output is further from the exact result than the bound allows |

Both are numerical measurements of one recorded call.

- **`Q8_0_GEMV_B1` is experimental.** Its inequality has a derivation on paper that no proof system has checked. A satisfied result is a measured bound check on that call, not a machine-checked proof, and doesn't show the bound holds on other inputs.
- **The bound is loose.** Real faults that change the arithmetic can stay well inside it, so a satisfied `Q8_0_GEMV_B1` doesn't rule out small defects. That's why there are two contracts.
- **`Q8_0_GEMV_SEQ`'s order was chosen to describe LARQL's own CPU kernel.** Passing shows this recorded output matches the declared program, not that the declared order is the right one.
- **A witness is the engine's report.** These contracts judge the recorded output. They can't show the production kernel produced it, and a faulty or malicious engine could forge a witness.

## Patch contracts: `larql-verify-patch/1`

The same arrangement, for whether a compiled container implements what a `.vlp` patch declares of a base container. It answers `VERIFY PATCH`.

```text
<verifier> patch --contract <id> --patch <patch.vlp> --base <dir> --container <dir>
```

The exit status, stdout and the rules for an acceptable answer are as above, with these differences:

| Field | Meaning |
|---|---|
| `schema` | Exactly `larql-verify-patch/1` |
| `patch.path`, `base.path`, `container.path` | The values asked about, unchanged. `sha256` is the verifier's digest of each |
| `recomputed_from` | What the expected result was derived from. For `STRUCTURED_REMOVE_DIRECTION`: the operands and the base weights, **not the compiler's ledger** |

There's no `source`.

**What a verdict covers.** `status` is the verdict on the weights and is unchanged. Three further fields, additive, say what it does not cover, so a satisfied weight check can't be read as more:

| Field | Values | Meaning |
|---|---|---|
| `numerical_satisfaction` | `satisfied`, `violated`, `could_not_evaluate` | The same as `status`: do the actual BF16 weights implement the declared transformation |
| `ledger_integrity` | `not_checked` | The ledger is not read, so nothing is claimed of it. A corrupted ledger leaves the weight verdict as it was |
| `provenance` | `not_checked` | Never `satisfied` by this contract. `provenance_detail` breaks it down: `base_binding` is `satisfied` when the patch was judged (a stale binding is refused) and `could_not_evaluate` otherwise; `operand_origin`, `operand_derivation` and `op_digest` are `not_checked` |

| Contract | What it measures | What `violated` means |
|---|---|---|
| `STRUCTURED_REMOVE_DIRECTION` | Every element of each edited tensor equals the BF16 result of the declared `remove_direction` recomputed on exact rationals (declared columns), or the base (all other elements), and every other BF16 tensor equals the base | Some element differs. `offending` names the tensor and the first element, with the expected and found bits, worst first, and sums to `violations`. Past ten entries, the rest are folded into one |

**Before judging anything, the verifier checks** that the patch holds only `structured_weight` operations of an implemented profile (`f64-seq-rne1/v1`, `f64-seq-rne2/v1`), that each op's binding matches the base (the SHA-256 of its `index.json` and the representation's payload digest), that operands and columns fit the tensor, and that no two ops declare the same column. Otherwise the answer is `could_not_evaluate`. Both containers are read by the validating reader, and all three inputs are digested again afterwards: a change during the evaluation is `could_not_evaluate`.

**What it does not establish:** the derived (quantised) representations a compile re-derives, the digest the op carries (which detects accidental damage, not tampering), and the operand's `origin`. It recomputes with exact rational arithmetic, not by running LARQL's interpreter, so agreement between the two is evidence that neither shares the other's mistake; the interpreter's profile definitions are the common specification.

## How a container directory is read: pack, residency and ledger contracts

A container is its files, by relative path and bytes. A regular file is read where it is. **A symlink is refused**, as
it always was, with one exception: a Hugging Face snapshot, the layout `larql pull` leaves
(`<cache>/models--<org>--<name>/snapshots/<revision>/`, each file a link to `../../blobs/<sha256>`). The layout is
decided from the structure, `snapshots/<revision>` with a real directory `blobs/` (not a symlink) beside
`snapshots/`, in a repository directory named `models--…`. A directory merely named `snapshots` is an ordinary
container.

**The trust boundary for a followed link.** In a snapshot, a link is followed only straight to a regular file whose
directory is that repository's `blobs/`, compared by device and inode, not by name. The link's target is walked one
component at a time from the link's own directory, each directory opened relative to the last with `O_NOFOLLOW`, so
no symlink is passed through unseen. Any symlink met on the way is refused, whether it is a directory component, a
second link in a chain, or a link inside the snapshot or inside `blobs/`; so is a target in another snapshot, in
`refs/`, below `blobs/` or anywhere else. A link out of a snapshot is never followed beyond one hop.

Anything else is `could_not_evaluate`, with the reason:

| Entry | Reason |
|---|---|
| A symlink in an ordinary container | `<path> is a symlink; this contract reads regular files only` |
| A snapshot link to a place other than a file directly in `blobs/` | `<path> is a symlink that escapes its boundary: it resolves to <place>, not a file directly inside <blobs> (hf_snapshot layout)` |
| A snapshot link whose target passes through another symlink (a directory link, a chain, a loop) | `<path> is a symlink whose target passes through another symlink, <place>: a snapshot file must link straight to a file in <blobs>` |
| A snapshot link to nothing | `<path> is a dangling symlink: its target '<target>' does not exist` |
| A snapshot link to a directory in `blobs/` | `<path> is a symlink to a directory (<place>); this contract reads regular files only` |
| A snapshot link to a FIFO, device or socket in `blobs/` | `<path> is a symlink to a file that is not a regular file (<place>); this contract reads regular files only` |
| A FIFO, device or socket itself | `<path> is not a regular file; this contract reads regular files only` (refused from `lstat` without being opened; one that appears in a race is opened non-blocking and refused on `fstat`) |
| A file that changes while it is read | `<path> changed while it was read: …`, or `<files> under <container> changed while it was read, so the bytes judged may not be the bytes hashed` |

**The bytes judged are the bytes hashed.** Every file of the container is opened once, by `os.fwalk` and an open
relative to its directory with `O_NOFOLLOW` (or, for a snapshot link, the walk above), checked to be a regular file
with `fstat`, and hashed from that descriptor. The descriptor stays open for the evaluation, and everything the verdict
reads comes from it: `index.json`, the system graph, the ledger, segment headers and tensors. The pinned segment reader
in `refcheck/`, which takes a path, is given `/dev/fd/<n>`, the name of that open descriptor, and the verifier checks
first that the name leads to the same file. No file is opened by its name again, so a link repointed or a file renamed
over after the digest cannot change what is judged. When the verdict is complete, each descriptor's size, modification
time and status-change time are compared with those it had when it was hashed; if any differs, every finding is
withdrawn and the answer is `could_not_evaluate`. A container with more files than the process may hold open raises
the soft open-file limit toward the hard limit, and is refused if that is not enough.

A followed file is hashed exactly as a regular file is, so the container digest, the file comparisons and every
recomputation cover the same bytes as for a regular copy of the container, and the answer is the same apart from where
the files were read. That is reported for each container as `<side>.resolution` (`layout`, `boundaries`,
`symlinks_followed`) and as the measurement `<side>: where its files were read`, where `<side>` is `container` or, for
a ledger contract, `base`.

**The post-run digest check.** After the contract has answered, the command digests each container again, by name,
with `checkpoint.container_sha256`, and withdraws a verdict whose container digest differs. That second read is a
separate walk: it follows file links with no boundary and skips symlinked directories, so it is not a boundary check.
What it adds is that the named directory still holds the bytes judged when the answer is returned. It does not detect
a change made and undone between the two reads; the descriptor check above covers that for writes to the files held,
and the descriptors themselves cover renames and repointed links.

**Concurrent modification: the threat model.** These guarantees hold against another local process that can write to
the container or the cache while the verifier runs:

- it cannot make the verdict rest on bytes other than those hashed and reported in `sha256`: a repointed link or a
  renamed file is not reread, and a write in place to a file held withdraws the verdict;
- it cannot make a snapshot link resolve outside `blobs/` through a directory link, a chain or a swap between check
  and open: a symlink met is refused, a directory opened with `O_NOFOLLOW` that has become a link is refused as a
  change, and the final directory is compared with `blobs/` by device and inode.

They do not cover:

- the container's own path and the directories above it: the verifier reads the directory named on the command line,
  and a process that can move it or its parents chooses what is judged, as the person running the command does;
- a write in place that leaves a file's size, modification time and status-change time unchanged. An unprivileged
  process cannot set a status-change time, but a file system with coarse timestamps can leave it unchanged for a write
  in the same clock tick as the file's previous change, and a process that can set the clock or write the block
  device directly is out of scope;
- a writer who replaces bytes before they are first hashed: the verdict is then honest about those bytes, and the
  digest reported identifies them;
- the `contract` (Q8_0_T2) and `patch` commands, and the operator contracts: they read their containers by name
  through other readers (the operator contracts refuse any symlink first). `patch` and the operator contracts compare
  a digest taken before with one taken after, so a change made and undone during the evaluation is not detected;
  `contract` digests its container once, before judging, and checks nothing after (issue #863).

The patch file of a ledger contract is not a container: it is read once, only as a regular file, never through a
symlink. The operator contracts read a container with no symlinks at all (above).

## Pack contracts: `larql-verify-pack/1`

The same arrangement, for whether a container's re-derived (quantised) representations are what their declared derivation
rule produces from the container's own canonical weights ([q8-0-pack-derivation.md](q8-0-pack-derivation.md)).

```text
<verifier> pack --contract <id> --container <dir>
```

The exit status, stdout and the rules for an acceptable answer are as above, with these differences:

| Field | Meaning |
|---|---|
| `schema` | Exactly `larql-verify-pack/1` |
| `container.path` | The value asked about, unchanged. `sha256` is the verifier's digest of the directory |
| `derived_from` | What the expected bytes were derived from: the container's own canonical tensor bytes, by the rule the pack names |
| `derivations` | One entry per representation judged: the pack, its canonical source and that source's payload digest, the derivation rule and the codec |

A `violated` answer may carry `reasons` too: the parts of the container that could not be judged, beside the
violations found in the parts that were. A consumer shows both.

There's no `source`: the container is its own. `Q8_0_PACK_DERIVATION` is the one contract. It says nothing about whether
the canonical weights are the intended ones, whether the right tensors were quantised, or whether a kernel reads the pack:
see the contract document, §1 and §4.

## Residency contracts: `larql-verify-residency/1`

The same arrangement, for whether what a run made resident for each matrix operand is the declared derivation of a
container's stored weights, in the representation the run's policy selects
([execution-residency-v1.md](execution-residency-v1.md)).

```text
<verifier> residency --contract <id> --record <file> --container <dir>
```

The exit status, stdout and the rules for an acceptable answer are as above, with these differences:

| Field | Meaning |
|---|---|
| `schema` | Exactly `larql-verify-residency/1` |
| `record.path`, `container.path` | The values asked about, unchanged. `record.sha256` is the record file's digest; `container.sha256` the verifier's digest of the directory |
| `derivation`, `selection` | The two verdicts, each `satisfied`, `violated` or `could_not_evaluate` |
| `verdicts` | Each in full: `status`, `violations`, `offending` (each finding tagged with its `half`), `reasons`, and how many operands were judged |
| `failed_halves` | The verdicts that are not `satisfied`, by name |
| `uncovered_objects` | Objects of the container with stored matrices that the record does not name. Listed, not judged: a `satisfied` answer is about the objects the record covers |
| `selection_inputs` | The cache size and settings the record reported, which the selection verdict used. Reported, not established |

`status` is `satisfied` only when both verdicts are. `EXECUTION_RESIDENCY_V1` is the one contract. The record is the
engine's own report: the contract says nothing about whether a kernel consumed what was recorded.

## Ledger contracts: `larql-verify-ledger/1`

The same arrangement, for whether a compiled container is what its own weight-patch ledger declares of a base container. A
`weight-patches/v4` ledger carries every op it applied except `remove_direction` ops on a tensor it records by result
bits; for those the patch can be given as well ([weight-patches-v4.md](weight-patches-v4.md)).

```text
<verifier> ledger --contract <id> --base <dir> --container <dir> [--patch <file>]
```

`--patch` is optional: the `.vlp` the container was compiled from. A tensor edited only by `remove_direction` ops is
recorded by its result bits, with the ops' digests in `origins` and the ops themselves nowhere in the ledger
([weight-patches-v4.md](weight-patches-v4.md) §3b). Without the patch that tensor's numerical half is
`could_not_evaluate`. With it, the patch's `remove_direction` ops on that tensor are admitted exactly as a ledger's ops
are (binding, digest, bounds, disjoint columns), each must be one of the ledger's `origins`, and the tensor is
recomputed from the base and compared in full; the ledger's edits must be exactly the elements the ops change.

What is held of the patch, and what is not:

- **Every `remove_direction` op in it** must be one the ledger accounts for, with its digest intact: on a tensor the
  ledger records by result bits it must be one of the ledger's `origins`; on a tensor the ledger records as an
  operation target (one that also has a low-rank op) it must be one of the removals that target records, and the
  ledger's own record of it is what is judged. One that is neither, or that names no tensor, is a ledger violation:
  the patch is not the one this container was compiled from. A removal the verifier cannot admit for another reason
  (a field or a numerics profile it does not know) is not judged and is reported as such. An entry of `operations`
  that is not an object is not read.
- **Ops of other kinds are not read.** A low-rank op is judged from the ledger's own record of it, so the answer does
  not attest the patch as a whole, and the patch's header (`version`, `base_model`, `base_checksum`) is not read:
  each op binds itself to the base through its source and its digest.
- **A patch never makes a violation disappear.** One that cannot be read (no such file, a directory, a symlink, not
  JSON), or whose ops on a tensor cannot be used, leaves the ledger judged as it is without a patch, each
  result-bits tensor held to the bits the ledger records. The numerical half is then `could_not_evaluate`, with the
  reason, **even for a ledger that needs no patch and would be `satisfied` without one**: evidence was asked for and
  could not be used, so the answer does not pass on the rest.
- The patch must be a regular file. It is read once: `patch.sha256` in the answer is the digest of the bytes judged.

The exit status, stdout and the rules for an acceptable answer are as above, with these differences:

| Field | Meaning |
|---|---|
| `schema` | Exactly `larql-verify-ledger/1` |
| `base.path`, `container.path` | The values asked about, unchanged. `sha256` is the verifier's digest of each directory, as for `contract` |
| `patch.path`, `patch.sha256` | Present only when a patch was given: the value asked about, and the digest of the bytes that were judged |
| `recomputed_from` | What the expected result was derived from: the base's weights and the operands the ledger records, and, when a patch was given, its `remove_direction` ops. The ledger's hashes and counts are checked, never used as expected values |
| `numerical_satisfaction` | `satisfied`, `violated` or `could_not_evaluate`: does every element of every tensor the ledger names equal the bits recomputed from the base and the ops (§7 step 3, with step 6 for a sham) |
| `ledger_integrity`, `provenance` | The other half, one verdict reported under both names: the ledger is bound to this base, every op is intact and admissible, every digest and count agrees with the containers and the recomputation, and nothing outside the edit changed (§7 steps 1, 2, 4, 5) |
| `verdicts` | Each half in full: `status`, `violations`, `offending` (each finding tagged with its `half`), `reasons` and `measurements` |
| `failed_halves` | The halves that are not `satisfied`, by name: `numerical_satisfaction`, `ledger_integrity_and_provenance` |
| `provenance_detail` | `base_binding` and `op_digest` (the §3a digest of every op recomputed and compared), each `satisfied`, `violated` or `could_not_evaluate`; `operand_origin` is `not_checked` |
| `engine_reported` | What the ledger says about the engine that wrote it: its schema, `writer`, `rounding`, the derived representations' encoders and the ledger's SHA-256. Reported, not established |
| `verifier` | This program only: name, version, code digest. Nothing in it comes from the engine |

There's no `source`.

**The two halves are kept apart.** `status` is `satisfied` only when both are. It's `violated` if either is, and `could_not_evaluate`
otherwise. `offending` holds both halves' findings, each tagged, worst first, and still sums to `violations`. Past ten, the rest are
folded into one entry, and the full lists stay under `verdicts`. A container whose bytes are right but whose ledger is inconsistent, or
the reverse, isn't verified, and `failed_halves` says which half failed. Which half a refusal belongs to follows §7a of the ledger
contract:

| Defect | Numerical half | Ledger half |
|---|---|---|
| A malformed, stale, overlapping, out-of-bounds or wrongly targeted op, an op whose digest isn't intact, or whose `operands_sha256` contradicts its operands | `could_not_evaluate` for that tensor | `violated` |
| A tensor-level record that contradicts the containers (`base_tensor_sha256`, `result_tensor_sha256`, `changed_elements`) | judged | `violated` |
| An unknown schema, op kind, op field or profile | `could_not_evaluate` | `could_not_evaluate` |
| A wrong element, inside or outside the footprint, where the ops are sound | `violated` | judged |
| A changed tensor or file outside the edit | judged | `violated` |

| Contract | What it measures | What `violated` means |
|---|---|---|
| `WEIGHT_PATCHES_V4` | Every element of each edited tensor equals the BF16 result of the ledger's ops recomputed on the base with the verifier's own implementation of `conformance/vlp-numerics` v1 and v2, or the base outside them; and the ledger is bound to the base and consistent with both containers | `failed_halves` names the half. `offending` names the tensor and the first wrong element with the expected and found bits, or the ledger field that disagrees |

**Before judging anything, the verifier checks** that the edited and re-derived segments of both containers pass its validating reader
(framing, an unambiguous tensor table and both digests), that every other segment file hashes to its own index entry, and that the
compiled `index.json` names a ledger. Those other segments are never parsed: each is judged as a whole file, byte for byte against the
base's (§7 step 4). A container that fails, or a ledger of an unknown schema, is
`could_not_evaluate`. Both directories are digested again afterwards, and a change during the evaluation is `could_not_evaluate`.

**What it doesn't establish:** the content of re-derived (quantised) representations, whose digests it chains to the compiled canonical
payload without re-quantising; where the operands came from; and `candidate.json`, which every compile regenerates and which isn't an
authority for anything checked. An element target that records `result_bits` of an op the ledger doesn't carry is held to its recorded
bits under the ledger half, and its numerical half is `could_not_evaluate`. The op digest detects damage and casual edits. It isn't a
signature: someone who rewrites an op can re-seal it, and then only the recomputation can object.

## The contract `Q8_0_T2`

LARQL's own verifier, [`verifier/`](../../verifier/README.md), implements this protocol for one contract, `Q8_0_T2`. It accepts only
source checkpoints whose hashes it pins, which today means Qwen3-0.6B at `c1899de2`. Anything else is `could_not_evaluate`. A different
verifier can be configured instead.

The contract's bound, T2, is derived from ggml's reference encoder:
`|x − q·d₁₆| ≤ d₁₆·(½ + 2⁻¹² + 2⁻¹⁶ + 127·2⁻¹¹) + 127·2⁻²⁵`, for an element `x` in a block with stored scale `d₁₆` and code `q`.

A result is a numerical measurement of one container. It is not a formal proof, and not a claim about the encoder that produced
the container.
