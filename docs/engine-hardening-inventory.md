# Engine hardening inventory (ENGINE-HARDEN-001)

**Date:** 2026-12-12. **Read at:** `c964e417b`. **Status:** for review.

This lists what the engine already guarantees, where it falls short, and what to change. Section 5 holds the
decisions that need a review before anyone writes code.

## 1. Summary

- The engine already has most of the parts: one traversal, immutable prepared weights, a settlement rule for failed
  blocks, source stamps, an execution identity and fail-closed weight edits. **The main problem is that they are not
  used everywhere.** Very little needs inventing.
- Four defects are reproduced by failing tests and have fixes (section 3, A). Each fix routes a code path through a
  rule that already existed.
- The most serious server defects were in the VINDEX2 paths: a panic, one session's answers marked publicly
  cacheable, and edits that could cross from one model to another. All three are reproduced and have fixes.
- `verify` does not cover the model description. Changing one number in `system_graph.json` changes what the model
  computes, and every verify command still passes (section 3, F1).
- Resident LQL execution is possible with existing pieces, but not by using the source stamp as it stands
  (section 5.1).

Evidence labels: **reproduced** means a test fails without the fix. **read** means the code path was followed by
hand. **reported** means an audit pass found it and nobody has checked it a second time.

## 2. What to keep and reuse

| guarantee | where | used by |
|---|---|---|
| One traversal for prefill, decode, capture and intervention; observing does not change results | `opplan/exec/traverse.rs`, `decode/run.rs` | all VINDEX3 callers |
| Prepared weights are immutable; per-request state lives in the session | `PreparedOperands`, `PreparedVindex3` | the server; LQL reloads instead |
| A failed block is put back, or its state is refused from then on | `settle_block`, `KvState::invalidate` | blocks; single steps and prefill after fix A2 |
| A prepared image can tell whether its source changed | `SourceStamp`, `ensure_current_for` | **tests only** |
| Every setting that can change a value is classified, and a test refuses a new unclassified one | `exec/identity.rs`, `SETTING_FATES` | the identity record |
| Pending weight edits fail closed when the edit set and the weights disagree | `knowledge/live_weights` | LQL |
| A run must prove it read every patched tensor | `OperandOverrides::ensure_patched_read` | LQL |
| Applying, saving, removing and inserting are all-or-nothing | `install_snapshot.rs`, LQL patch lifecycle | LQL |
| Load refuses to exceed a memory budget | `load_within`, `ResidencyBudget` | the CLI only |
| Refusal kinds shared between crates | `larql-execution` | router, server, CLI |

## 3. Defects

### A. Reproduced, with fixes

| # | defect | effect | fix |
|---|---|---|---|
| A1 | The lowered Metal `step` ran past the K/V capacity; an unknown token id panicked | reads and writes outside the session's rows | `fix/metal-step-admission` |
| A2 | A failed `step` or prefill was not settled | a retried prefill attended to the failed prompt's rows; recurrent state could advance twice | `fix/settle-every-advance` |
| A3 | A token id past the embedding table panicked in batch prefill | `vindex3 exec --tokens` could crash the process | same branch |
| A4 | VINDEX3 `DELETE` of a composed slot removed only its gate vector | `INFER` matched neither the original model nor the edited one | `fix/v3-delete-composed` |

### B. Open, serving and sessions

| # | defect | evidence | proposed change | size |
|---|---|---|---|---|
| B1 | WebSocket `INFER` took a blocking lock inside async code, which Tokio answers with a panic | reproduced | `fix/ws-infer-blocking` | small |
| B2 | `DESCRIBE` sent `Cache-Control: public, max-age=86400` even when the answer came from one session's patches, and no `Vary` | reproduced | `fix/describe-cache-identity` | small |
| B3 | The server's describe cache ignored `verbose`, cut `min_score` to a whole number, and kept answers from before a shared patch, an insert or a model reload | see the branch's tests | same branch: the key holds every parameter and an edit count | small |
| B4 | A session edit could reach a model other than the one the session is bound to. Apply, insert, list and remove all lacked the check, and a patch after expiry brought back the expired session's edits | reproduced for apply; see the branch's tests for the rest | `fix/session-model-binding`: one check on the session, used by every edit path | small |
| B5 | A client that disconnects during load or unload can leave the model lifecycle stuck | reported | finish the transition in a detached task | medium |
| B6 | Removing a server patch also drops edits made through `/v1/insert` | reported | replay both lists, as LQL does | medium |
| B7 | VINDEX2 chat and completions ignore patches that `INFER` honours | reported | refuse, or honour them | decision |
| B8 | Server K/V can outlive a reload under the same model id, because `ContinuationAuthority` has no weight identity | reported | include the `ModelAuthority` digest | small |
| B9 | No cancellation inside the decode loop: an abandoned request runs to its limit | reported | check a flag between tokens | small |
| B10 | The server's cache of FFN outputs is keyed on which features fired, not on how strongly, and the output depends on both. It also ignores a layer whose only edit is a `DELETE`. **Dormant:** it needs gate vectors on the heap, and a loaded vindex maps them, so no server fills it today. Loading gates onto the heap would turn it on and return one input's output for another | a test on a loaded vindex shows every output correct and repeats computed again; the key read | remove the cache, or key it on the input and on an empty edit list. `docs/ffn-cache.md` and ADR-0002 describe it as running | small |

### C. Open, numerical authority

| # | defect | evidence | proposed change | size |
|---|---|---|---|---|
| C1 | `vindex3 auto-rep` opens its *reference* arm with `RepresentationSource::Auto` (`vindex3_cmd/measure.rs:454`). On the CPU, `auto` replaces each BF16 matrix larger than the L2 cache with a Q8 copy made at load. `exec` and `measure` stopped doing this in November; `auto-rep` was missed | read; test written | `fix/auto-rep-reference-bytes`: use the same default as the other commands | small, but past results need a look (5.4) |
| C2 | `OperandStore::open` defaults to `Auto` although it is documented as canonical (`operands/open.rs:77`) | read | make callers name the source | medium |
| C3 | The Metal f32 buffer cache is keyed on address and length (`buffers/mod.rs:75`); a freed temporary can hand its address to a new one | read; wrong output not shown | use uncached buffers for temporaries | small |
| C4 | The execution identity leaves out instruction set, BLAS and build, and excludes the Metal settings | reported | add them before the digest is used as a cache key | medium |
| C5 | Nothing states whether an operator is exact, certified approximate or empirical | reported | a declared field on each lowering | decision |

### D. Open, safety and refusals

| # | defect | evidence | proposed change | size |
|---|---|---|---|---|
| D1 | About 221 of 391 `unsafe` sites have no nearby `SAFETY:` comment. Most are in `larql-compute` (99), `larql-compute-metal` (45) and `larql-vindex` (38) | counted by script, so approximate | write them crate by crate, then turn on `clippy::undocumented_unsafe_blocks` per crate | medium |
| D2 | K/V state from a different model with the same layer count is accepted; other mismatches panic | reported | compare geometry and refuse | small |
| D3 | A refused Kimi device chain leaves recurrent state advanced | reported | settle it like the CPU path | medium |
| D4 | Unchecked arithmetic on sizes read from files (`construct.rs`, `routed.rs`) | reported | checked arithmetic and a malformed-file test | small |
| D5 | Positions beyond a rotary model's declared maximum are accepted without notice | reported | refuse, or report | decision |

### F. Open, container integrity

Found with the VINDEX3 compatibility work, which probed the released 0.5.0.

| # | defect | evidence | proposed change | size |
|---|---|---|---|---|
| F1 | `index.json` hashes every segment but not `system_graph.json`. A changed attention scale changed the logits while `vindex verify` and `larql verify` both passed | reproduced on a one-layer fixture | an optional hash of the graph in the index, checked when present; existing containers stay valid | decision |
| F2 | A field the reader does not know is ignored by inspect, verify and exec, so an older release can run a newer container without the part it does not understand | reproduced by the compatibility probe | `verify` reports unknown fields; execution refuses them inside the execution surface | decision |
| F3 | A newer graph schema is refused with advice to re-encode an old container | reproduced by the compatibility probe | say that the container is newer than the reader | small |

### E. Qualification

| # | gap | status |
|---|---|---|
| E1 | `larql-lql-ci`, `larql-server-ci` and `larql-cli-ci` skipped gates that CI runs | fixed on `ci/local-gate-parity`, with a check that keeps them aligned |
| E2 | `larql-router` and `larql-router-protocol` have coverage floors that neither CI nor any per-crate gate applies | open |
| E3 | No test drove random sequences of edits, rollbacks, resets and inference against a clean run | two now do: LQL edits on `test/edit-sequences`, and decode calls with injected failures on `fix/settle-every-advance`. Still to add: overlapping edits, several models, weight-policy changes, concurrent sessions, Metal |
| E4 | The fault-injection backend lived inside one test file | now shared by A2's tests |
| E5 | 67 open dependency alerts, mostly low-severity `filelock` and development-time npm. One is critical (`cross-spawn` in `observatory/`) | open; lockfile updates |

## 4. Duplicated abstractions

1. **Two settlement rules.** Blocks settled their state while steps and prefill did not. A2 leaves one rule.
2. **Two token checks.** Decode refused an unknown id and batch traversal did not. A2 leaves one.
3. **Two ways to hold a model.** The server uses `PreparedVindex3`; LQL reloads for each statement. Section 5.1 gives LQL the server's.
4. **Two patch stacks.** The VINDEX2 `PatchedVindex` and the VINDEX3 `KnowledgeOverlay` carry the same contract
   separately. A4 is a place where a copied rule did not fit its new home. They should not be merged; a shared test
   suite should run against both.
5. **Three caches with their own keys.** The describe cache, the Metal buffer cache and the dormant FFN cache each
   invent an identity. New caches should take theirs from the engine.

## 5. Proposals for review

### 5.1 Resident execution in LQL

**Goal.** A session keeps its weights between statements, and a result is always bit-identical to a fresh load.

**Why the existing stamp is not enough.** LQL builds a new `OperandOverrides` for each statement, and each gets a new
process-wide id. The stamp would therefore never match, and an edited image would be reloaded every time. The proof
that every patched tensor was read is also recorded during loading, so a reused image would fail it.

**Proposal.**

1. The engine owns one `ResidentModel`: a `PreparedVindex3`, the override set it was built from, that set's digest and
   its read proof. Callers ask for "the image for this source" and cannot supply a stale one.
2. The key is the model authority, the set of edit digests, the weight policy and the backend identity. Any difference
   means a new image.
3. `USE`, patch changes, edits and policy changes need no explicit invalidation, because the key changes. Dropping old
   images is then about memory, not correctness.
4. Budget: reuse `ResidencyBudget`. Over budget, LQL falls back to loading per statement, and says so.
5. Residency is chosen per session and is off by default until it is qualified.

**Measured so far (Qwen3-0.6B, prototype):** 15 to 19 times faster on short repeated requests. Peak memory was 5.2 GB
when reloading and 8.0 GB when resident with an edit pending, because two whole models were held.

**Accept when:** random sequences of edit, undo, remove, rebind and infer match a clean process bit for bit, on at least
two architectures; every key field has a test that changes it and sees a new image; peak and steady memory are reported
separately.

### 5.2 Sharing unedited layers

**Proposal.** Hold each prepared layer behind a shared pointer. An edited image reuses every layer the edits do not
touch and prepares only the rest, so a one-layer edit costs about one layer of memory.

**Open questions.** Tied embeddings are one tensor used at both ends. Memory accounting counts bytes per image and must
not count shared bytes twice. The change touches every constructor of a prepared image.

**First step:** a measured prototype on one architecture. No merge without a second review.

### 5.3 Decisions needed

The first three came from the review of the engine; 4 to 6 from the fixes.

1. What should VINDEX3 `DELETE` mean for execution? An edge composed in the session now goes completely (A4). A slot
   **stored in the container** is hidden from browsing, but `INFER` still computes it. VINDEX2 treats it as
   contributing nothing, and the language reference says "remove edge(s)".
   *Recommendation:* make `INFER` agree with browsing, by treating a deleted stored slot as contributing nothing. That
   meets the complete-deletion guarantee. The cost is that an existing patch containing a `DELETE` will compute a
   different answer than it does today, so it needs your approval and a release note. Until then, the reference should
   say what happens now.
2. Should the remaining VINDEX2 server defects be fixed, or the paths retired? *Recommendation:* fix B1, B2 and B4
   now, because they crash or cross a session boundary, and weigh the rest against retirement.
3. Should every operator declare itself exact, certified approximate or empirical (C5)? *Recommendation:* yes, as
   metadata first, with no change in execution.
4. Should the index carry a hash of `system_graph.json` (F1)? *Recommendation:* yes, as an optional field that new
   containers write and every verify command checks when it is there. Existing containers stay valid and read as
   "not covered".
5. Should execution refuse an unknown field inside the execution surface (F2)? *Recommendation:* report it in `verify`
   first, then refuse in execution once the published containers are known to have none.
6. `DESCRIBE` tells shared caches to keep an answer for a day, so a CDN can serve an answer from before a shared patch,
   and it says `public` even on a server that requires an API key. The server's own cache is fixed by B3.
   *Recommendation:* `no-cache`, so a CDN checks before reusing, and `private` when a key is set. This changes a
   documented header.

### 5.4 Past results that used a quantised reference

`MEASURE-PLAN-3` and `AUTO-REP-LANDSCAPE-1` compared candidates against the CPU `production` backend under `auto`.
Before 6 November the load step did not count Q8 copies, so the committed anchor receipt says `runtime_quantised: 0`,
and that number cannot be trusted.

- **Likely effect:** the reference was mostly Q8 rather than BF16. `AUTO-REP-PRIOR-1` measured `production` against
  `reference` on the same model at a mean KL of 2.1e-3 and 97.6% top-1 agreement, without an explanation. This would
  explain it.
- **Size:** the anchor's own mean KL is 8.7e-2, about 40 times larger, so a ranking between distant candidates should
  survive. A gate set close to the anchor, or a claim about small differences, may not.
- **Not affected:** receipts whose reference is a lowered Metal backend or a stored pack (`head-fid-2`, `nvfp4-q8-1`,
  `measure-plan-1`).
- **To settle it:** repeat the anchor with the fix and compare. The Granite container has to be rebuilt first.

## 6. Order of work

1. Land the fixes in A and the gate alignment in E1.
2. B1, B2 and B4; then C1, with a check of past optimiser results.
3. Extend the random-sequence tests (E3). They run against today's reload path, so they are trusted before anything
   resident depends on them.
4. Section 5.1 after review, then the prototype in 5.2.
5. C4 before any cache is keyed on the execution identity.
6. D1, one crate at a time.

## 7. Qualification for each change

- A test that fails without the fix.
- Comparisons of bits, not tolerances, and at least one further step after the one under test.
- Failure injected at the latest point the operation can fail.
- No change to the canonical numerical contract, to any coverage floor, or to existing LQL syntax.
- `make larql-<crate>-ci` clean before the pull request opens.
