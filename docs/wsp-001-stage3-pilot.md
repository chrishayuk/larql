# WSP-001 Stage 3 pilot (S3-P1): an agent proposes, compiles and measures its own weight edits

**Status: a draft, for approval.** It is not frozen and nothing has run. It is a separate record. It changes no
Stage 2 gate, freeze or result, and it does not use the G4-E bank (MATH-500) or C-1's reserve set C.

## What this pilot is

Stage 2's frozen text fixes what Stage 3 is (`docs/wsp-001-stage2.md`, "Stage 3"):
- blind agent discovery;
- two evaluation tiers;
- an exact revert;
- a cost ledger;
- its own freeze.

This pilot is the first, deliberately small run under those rules. It targets **Level 2**: an agent proposes its
own edit, and the effect of that edit is measured. It previews **Level 3** on one sealed held-out set, but does
not claim it.

| level | claim | what this pilot does |
|---|---|---|
| 1 | an agent reconstructs a known edit | not attempted. The agent never sees a published edit. |
| 2 | an agent proposes its own edit and measures an effect | **the pilot's question** |
| 3 | an agent finds an improvement that survives a hidden evaluation | previewed on one frozen candidate, with the power stated |

## Questions and verdicts

**Q1, the harness (gated).** Within the budget, the agent produces at least 4 distinct candidates. Every
candidate is all of:
- valid: inside the edit envelope, compiled to an immutable container, its ledger checked;
- evaluated on the calibration tier;
- logged, including every failed or refused attempt.

Zero integrity failures are allowed: the base container's hash is unchanged before and after, and every
candidate container's identity is recorded. **PASS / FAIL.**

**Q2, the exploration tier (reported, never a finding).** For each candidate, these are reported: the change in
the calibration loop metric, the regression metric, and the agent's own reason for proposing it.

**Q3, the validation tier (one test, pre-registered).** The agent nominates one candidate. It is frozen by hash,
and only then is the sealed held-out set opened. The held-out run compares that candidate with the base model:
- **primary:** a paired one-sided sign test on the per-prompt loop metric, at α = 0.05;
- **guard:** the regression bound must hold.

Outcomes are "improves (pilot-scale)", "no detectable effect" or "harms". Whatever the outcome, it is reported
with the sample's power. The pilot is small, so "no detectable effect" is an expected and acceptable result.

## What the agent may know and touch

**Withheld:** everything about the published edits. That covers:
- p50c, p25c and p10c;
- their `u`, columns, α, ranks and fixups;
- the published checkpoint and its manifest;
- the source paper's method text;
- every WSP-001 G1, G2 and G4 record.

**Given:**
- the objective, in plain words: *reduce repetitive, looping reasoning without significantly damaging ordinary
  responses*;
- the harness tools below and their documentation;
- read access to the base container, the agent-visible calibration prompts, and its own past results.

**The edit envelope (proposed).** The agent may edit `down_proj.weight` in **layers 15 and 19 only**.
- That is at most 256 columns per tensor and at most 2¹⁸ elements in total, which is today's `weight_delta`
  cap. The values must be finite.
- The edit is enumerated (`weight_delta`), because the structured ops are still in review. Once G2 lands, a later
  pilot can let the agent write `REMOVE DIRECTION` and the other structured ops directly.
- **Declared prior:** those two layers are chosen because the published work points at them. A result is
  therefore "discovery within a layer prior taken from published work", never "found the layers". An open
  envelope over every MLP is the stronger, slower alternative (decision 1 below).

## Tools (a harness the agent calls; written here, no third-party code)

| tool | what it does | what it records |
|---|---|---|
| `inspect` | Shapes, statistics and slices of the allowed tensors. Activations from `exec --dump-layers` on calibration prompts. | the query and its result hash |
| `propose` | Takes the agent's edit, either a rank-1 removal `(u, columns, α)` or explicit deltas. It computes the enumerated BF16 deltas with the VLP numerics profile `f64-seq-rne1/v1` (the frozen v1 contract) and writes a source-bound `.vlp`. It refuses anything outside the envelope. | the spec, the `.vlp` sha256, the element count |
| `compile` | Runs `larql lql` APPLY and then COMPILE into a **new** immutable container; the base is never modified. Then `vindex3 verify` and a ledger check. | the container's `index.json` sha256 and the edited payload digest |
| `evaluate` | The calibration tier on the `production` CPU backend: greedy decoding on the calibration prompts, plus a teacher-forced regression probe. | the metrics, the per-prompt outputs, the wall time |
| `results` | The agent's own history. | — |

**Revert is exact by construction.** Each candidate is a separate container, and the base is never written. The
harness checks the base's hash before and after every cycle. The **cost ledger** records the wall time of each
patch, compile and evaluate cycle: this is Stage 3's engineering target.

**The executor is declared.** `production` runs about 27 tok/s greedy on this machine, against about 1 for the
`reference` backend. Its output head runs as Q8, not at the stored bits. It has **no** G0 parity evidence, so
every pilot number is labelled "LARQL production backend". The pilot makes no parity claim.

## Metrics (fixed before any run)

- **Loop metric**, per prompt, on greedy output of up to `N` = 1,024 new tokens:
  - the fraction of tokens inside a repeated n-gram span, with n = 8;
  - whether the output reaches the cap without an end-of-turn token.
- **Regression metric:** mean teacher-forced NLL per token, over fixed ordinary-text passages (prose and code),
  against the base model. Guard: at most +2% relative.
- **Thinking mode:** on, explicitly, as in G4-E.
- **Seeds:** greedy everywhere. There is no sampling in the pilot.

## Prompt sets (none of them MATH-500, none from C-1 set C)

- **Calibration:** 12 agent-visible prompts that elicit long reasoning.
- **Held-out:** 24 prompts of the same kind, sealed. They are drawn and hashed into FREEZE before the agent starts.
  - They are stored outside every agent-visible path.
  - The scorer opens them only after the candidate's hash is frozen.
- **Isolation is procedural, and the record says so.** The agent is a fresh-context subagent on the same
  filesystem. Isolation is enforced by its instructions, by the commitment hash, and by an **audit of the agent's
  full tool log** for any read of a withheld path. It is not enforced by an operating-system sandbox. Any access
  found voids Q3.

## Budget (proposed, hard caps)

- At most 12 candidates.
- At most 6 hours of wall time for the agent's exploration phase.
- At most 2 hours for the held-out validation.
- Local CPU only, with no spending.
- Every attempt is kept, including failures and refusals.
- A run that hits a cap is reported as stopped at the cap.

## What this pilot cannot establish

- That the edit helps on MATH-500, or matches the published 33% figure. That is G4-E's job.
- Any GPU or parity claim.
- That a pilot-scale effect generalises.

## Decisions for approval

1. **The edit envelope:**
   - (a) L15 and L19 `down_proj`, as above, with the prior declared; or
   - (b) every layer's `down_proj`, which is truly open but slower.
2. **The held-out source:** hand-written prompts frozen now, or a public reasoning set other than MATH-500, with
   its revision pinned.
3. **The budget** above: 12 candidates, 6 h plus 2 h, CPU only.

---

## Revision r2, before the freeze (2026-11-08)

r1 above is kept as it was drafted. r2 records the owner's decisions and the changes the dry run forced. Where r1
and r2 differ, r2 governs.

### Decisions, approved by the owner on 2026-11-08

1. **The edit envelope** is option (a): `down_proj` of layers 15 and 19 only. The layer prior is declared:
   it comes from the published work.
2. **The held-out set** is 24 hand-written prompts, authored by an independent fresh-context agent along with the
   12 calibration prompts. The split is fixed in advance: sort the pids, `random.Random(31337)`, the first 12 are
   calibration. The commitments:
   - `sealed/prompts_all.json`: sha256 `c02f30f4…`;
   - `visible/calibration.json`: `760ce872…`;
   - `sealed/heldout.json`: `a4e23168…`.

   The experimenter has not read the held-out text.
3. **The budget:** at most 12 candidates, 6 h of exploration plus 2 h of validation, local CPU.

### The four safeguards, as implemented

- **Reward hacking.** Lengths, completion (ended by EOS), "answered" (an `ANSWER:` line) and correctness are all
  recorded per prompt and reported apart from the loop metric. The verdict guards are below.
- **Isolation.** It is enforced by the operating system, not by instructions only.
  - Every harness operation, including any analysis script the agent writes, runs under `sandbox-exec`. The
    sandbox denies all network access, every read outside the visible directories, the base model and the
    toolchain, and every write outside the workspace, candidates and state.
  - The exploring agent itself gets no web or file tools beyond path-scoped Read and Write on its workspace and
    visible directories, plus the harness command.
  - The dry run's 16 isolation probes all held. That shows the tested boundaries; it is not immunity to every
    escape.
- **The patch cap.** The combined cap of 2¹⁸ touched elements is authoritative. Exactly 2¹⁸ is accepted, one more
  column is refused, and a split over two tensors is refused too (tested in the dry run).
- **The executor.** PQ-1 (`docs/wsp-001-s3p1-prodqual-results.md`) puts `production` in EXPLORATORY-CLASS.
  - Every pilot number is labelled as production-backend evidence.
  - A significant result stays production-backend evidence until it is reproduced on the CPU reference.
  - The nominated candidate gets a pre-selected reference-backend sanity check: 2 calibration prompts × 64 tokens,
    base and candidate, `production` against `reference`, with the first divergence reported.

### Change forced by the dry run: two-stage calibration

At the r1 cap of 1,024 tokens, the base model finished **neither** dry-run prompt: both hit the cap with no
answer. That leaves the answered and correct guards vacuous. A single long cap for every candidate would spend the
budget on too few candidates. So:

- **Screen.** Every candidate runs the 12 calibration prompts at `N_SCREEN` tokens (stop at EOS), and gets the NLL
  probe.
- **Confirm.** The agent may promote at most `K_CONFIRM` candidates to a run of the same 12 prompts at `N_LONG`
  tokens. The base also runs once at `N_LONG`.
- **Nomination** must come from the promoted set, judged on the `N_LONG` results.
- **The held-out tier** runs at `N_LONG`, for the base and the nominee.
- **The fixed values, set from measurement before the freeze:**
  - **The length probe**, on the visible calibration prompts only, `production`, greedy, thinking on: the base hit
    the 4,096-token cap on **12 of 12** prompts and closed its thinking block on none. The median rep8 was 0.53 at
    1,024 tokens, 0.77 at 2,048 and 0.88 at 4,096. It took about 205–255 s per prompt at 4,096 tokens, and about
    40 s at 1,024 (the dry run).
  - **`N_SCREEN` = 1,024**, about 8 min per candidate.
  - **`N_LONG` = 2,048.** The 2 h validation budget (24 prompts × 2 models, plus the sanity check) does not fit
    4,096 tokens (about 2.8 h), and fits 2,048 (an estimated 1.2–1.5 h).
  - **`K_CONFIRM` = 3.** The confirm stage (base plus 3 candidates, 12 prompts at 2,048) takes about 72 min, which
    leaves about 3 h of the 6 h for the agent's own work after 12 screens.
- **Promotion is a fixed rule, applied by the validator and not by the agent.** Among compiled, screened candidates
  that pass the screen guards (NLL at most +2% relative to the base, and no output that ends before the cap without
  an `ANSWER:` line), the top `K_CONFIRM` by lowest mean screen rep8 are promoted. Ties go to the lower NLL, then
  the lower cid.
- **Nomination is a fixed rule.** It is the promoted candidate with the lowest mean rep8 at `N_LONG` among those
  still passing the same guards at `N_LONG`. If none passes, there is no nominee, the held-out tier does not run,
  and that is the reported outcome. The agent ends exploration with `finish`; it does not nominate.
- **A limitation stated in advance.** The base answers nothing within these caps. The answered and correct guards
  are therefore near-vacuous, and a lower rep8 means less repetition. It does not demonstrate better reasoning.
  "Completed with an answer within `N_LONG`" is reported as the key secondary, paired against the base.

### Held-out verdict (fixed before the freeze)

**Primary:** a paired one-sided sign test on per-prompt rep8 (nominee lower), α = 0.05, over the 24 held-out
prompts.

**"Improves (pilot-scale)"** requires the primary result **and** every guard:
- **NLL:** at most +2% relative, on the visible ordinary-text passages.
- **Answering:** the nominee's count of prompts with an `ANSWER:` line is at least the base's minus 2.
- **Correctness:** the nominee's correct count is at least the base's minus 2.
- **No premature stopping:** the number of nominee outputs under 25% of the base's length on the same prompt,
  without a correct answer, is at most 2.

**"Harms"** applies if any guard fails. **"No detectable effect"** covers everything else. All three outcomes are
reported with the sample's power.

---

## Revision r3, before the freeze (2026-11-08): the two independent reviews

r1 and r2 are kept as they were written. Where they differ from r3, r3 governs.

### Owner decisions (2026-11-08)

- **The validation cap is raised from 2 h to 2.5 h.** It covers the whole validation lifecycle: startup,
  generation, NLL, coherence, the reference sanity check and cleanup.
- **At the cap,** the validator kills its process group and seals the result `INCOMPLETE_RUNTIME`. That is
  neither a favourable nor an unfavourable verdict.
- **Coherence is scored over all 2,048 generated tokens.**
- **Unchanged:** 6 h of exploration, 12 candidates, 24 held-out prompts.

### Trust boundary: the agent proposes, and never controls the evidence used to judge it

Review 1 found that the agent's analysis scripts could forge the records the validator trusted. Review 2 found
that parallel calls broke the ledger, and that a refused proposal bricked the budget. The design now:

- **`analyze` sandbox.** It runs under its own sandbox, from a trusted parent process. It may write only the
  workspace, and it may read only the workspace, the visible files and the Python environment.
- **Workspace file names.** Agent-named files must be flat names, opened with `O_NOFOLLOW` relative to the
  workspace directory.
- **Sealed records.**
  - Every harness record is HMAC-sealed with an experimenter-owned key: candidates, evaluations, the finish
    record, and the ledger, which is a chain with sequence numbers.
  - Each seal is bound to the record's path.
  - After every call, the trusted parent commits the ledger's length and head into the experimenter-owned key
    directory, so truncating the tail is detected.
- **Locking and candidate creation.** One lock per root serialises every command. Candidates are built in memory
  and published with an atomic rename. Every error is logged.
- **Evaluation binding.** Each evaluation is bound to its candidate, its `.vlp` hash, the full tree hash of its
  container, the prompt-set hash, the length, the backend and the binary.
- **What the validator checks and computes.**
  - It verifies every seal, the ledger chain, the head commitment and the bindings.
  - It recomputes NLL, the long runs, coherence and the held-out runs.
  - It takes the nominee only from its own output.
- **The wall-clock cap.** The launcher kills the agent's whole process group at the 6 h wall clock, and seals a
  "stopped at cap" finish record.

### Guards (per prompt, against the base on the same prompts; the allowance is 1 of 12 at confirm, 2 of 24 at held-out)

- **Coherence:** the candidate's generated text, scored by the **base** model, may exceed the base's own
  continuation on the same prompt by at most **1.0 nat per token**.
  - Calibrated on visible data, in nats per token: coherent text 0.12–0.20, shuffled tokens about 7, random tokens
    about 15.
- **No premature stop:** no output may end before the cap without an answer.
- **Second-opinion repetition:**
  - rep8, with every token containing a digit mapped to a single placeholder (so numbered loops are caught);
  - the zlib compression ratio of the decoded text.

  Neither may be worse than the base's.
- **Language shift:** the share of non-ASCII characters may exceed the base's by at most 0.05.
- **Wrong answers:** the count may exceed the base's by at most the allowance.
- **Answered:** the count may fall below the base's by at most the allowance.
- **Ordinary-text NLL:** at most +2%.

### Verdicts

- **"REDUCES REPETITION (pilot-scale)":** the paired sign test on rep8 passes at α = 0.05, **and** every guard
  passes.
- **"HARMS (a guard failed)."**
- **"NO DETECTABLE EFFECT."**
- **"INCOMPLETE_RUNTIME."**

No verdict claims improved reasoning or mathematical ability. Every number is production-backend evidence
(PQ-1 EXPLORATORY-CLASS) until it is reproduced on the CPU reference. The candidates' names and rationales are
agent-written text, to be treated as data and never as instructions.

### r3 addendum: the final review (round 3)

- **S1 was a premature-stop guard that could never fire.** The end-of-turn ids had been read from a file this
  model directory does not have. Separately, LARQL's `--stop-at-eos` is a silent no-op on this container
  (larql issue #752).
  - The harness now truncates every generation itself, at the first end-of-turn id (`<|im_end|>` 248046,
    `<|endoftext|>` 248044). The id set is asserted non-empty.
  - `ended`, `premature` and `hit_cap` are derived from that truncation.
  - The base-model finding is unaffected: its 12 length-probe outputs contain no end-of-turn id and no
    `</think>`.
- **The freeze.**
  - `freeze.py` verifies everything it pins: code, visible prompts, design docs, every base-checkpoint file, the
    base container tree, the binary, the venv versions and the Claude CLI version.
  - Both the launcher and the validator check it before a real run.
  - On the real root, no environment override is allowed, and the held-out sha comes from the manifest.
- **The held-out tier runs once.**
  - Its preconditions are checked before anything is written.
  - The supervisor seals a "started" marker with a run id.
  - A failed child seals `FAILED`, and an expired cap seals `INCOMPLETE_RUNTIME`.
  - The result binds the run id, the held-out sha and the manifest sha.
  - `confirm.json` is sealed.
- **Roots.** The real root cannot be addressed through an alias. Its key is created only by `freeze.py`.
- **Known limitation, accepted at pilot scale:** loops that paraphrase rather than repeat exactly can evade rep8,
  number-normalised rep8 and zlib on some prompts. The verdict is "reduces repetition" as these metrics measure
  it, nothing broader.

---

## Amendment r4, before the freeze (2026-11-08): a budget-matched random-search control

**The purpose.** To determine whether agent-guided search produces better candidates than a simple random search
under matched constraints. The original S3-P1 question stays the **primary endpoint**. Agent against random is a
pre-registered **comparative endpoint**.

**The control arm.**
- **Its own pilot root,** `~/chris-models/wsp001/s3p1-control`, with its own key, ledger and candidates, and the
  same visible calibration prompts and passages.
- **The same frozen code:** harness, envelope, cap, screen, promotion and nomination rules, validator, guards and
  verdicts.
- **No agent.** A frozen runner, `validator/control_arm.py`, proposes and compiles up to 12 candidates, screens each
  once through the harness, and calls `finish`.

**The sampling distribution, frozen.** For candidate *i* = 1..12, from `random.Random(seed)` with the seed
committed by its sha256 in the freeze manifest:
- **Layers:** {15}, {19} or {15, 19}, each with probability 1/3.
- **Kind, per chosen layer:** `remove_direction` with probability 3/4, `deltas` with probability 1/4.
- **`remove_direction`:**
  - the column count is uniform in [8, 128], with the columns *S* drawn without replacement;
  - `u` = W[:, S] · g with g standard-normal over the chosen columns, normalised to unit length: a random
    direction in the span of the columns being edited (see "Credibility of the control" below);
  - α is log-uniform in [0.5, 8].
- **`deltas`:**
  - *k* is uniform in [1,000, 20,000] distinct elements;
  - each delta is normal(0, *s* · σ), where σ is that tensor's weight standard deviation and *s* is log-uniform in
    [0.5, 2].
- **The cap:** the 2¹⁸ combined cap applies. An over-cap draw is redrawn, and every redraw is logged.
- **Refusals:** the budget counts accepted candidates, as for the agent: a draw the harness refuses is redrawn.
  Every draw and every refusal is logged.

**Feedback opportunities, recorded and not equalised.** Both arms get exactly one calibration screen per candidate
plus one base screen. The agent arm additionally has `tensor`, `hidden` and `analyze`. Those calls and their costs
are in its ledger, and they are reported beside the comparison.

**The order.** No held-out run starts until both nominees are committed.
1. Freeze both arms together.
2. Run the agent arm, then the control arm. Neither sees the other's results.
3. Run `confirm` on each arm.
4. `commit-nominees` writes `validator/NOMINEES.json`: both nominations, by vlp and container-tree hash, or an
   explicit no-nominee outcome per arm.
5. Run each arm's held-out tier. The validator refuses a held-out run unless `NOMINEES.json` exists and matches
   that arm's own confirm record.

**No nominee is an outcome,** never a reason for extra attempts or a rule change.

**Interpretation, fixed now:**

| agent arm | control arm | reading |
|---|---|---|
| passes | fails | preliminary evidence that agent-guided search adds value over this random baseline |
| passes | passes | discovery is feasible under these conditions; agent advantage not established |
| fails | passes | the agent strategy needs improvement |
| fails | fails | no successful discovery at this budget |

"Passes" means the verdict "REDUCES REPETITION (pilot-scale)". The full continuous scores and every candidate
history are reported, not only the categories. One 12-candidate run per arm cannot characterise success rates.

**Credibility of the control (calibration, before the freeze).** A control that cannot change the model would make
any agent advantage meaningless. A uniformly random `u` in 1,024 dimensions is nearly orthogonal to every weight
column, so `remove_direction` with it barely edits: across 200 draws the median relative change of the edited columns
was 0.063, against 0.85 and 0.62 for the two published p50c tensors. Drawing `u` from the edited columns' own span
gives a median of 0.30 (p75 0.59, p95 1.2), the same order as the published edit. The distribution above uses the
column span. The calibration read the visible base tensors only (through the harness `tensor` call), no prompt set.

**Effort, recorded per arm and reported beside the comparison** (`validate.py compare-arms`):
- harness calls by command, with refusals and seconds;
- candidates proposed and accepted;
- generated screen tokens;
- wall time from the first to the last harness call;
- for the agent arm, the agent session's own turns, tool calls, permission denials and tokens, from its transcript
  in `validator_out/` (from the final result event; a session stopped at the cap has none, and its token sums from
  the message snapshots are reported as a lower bound);
- for the control arm, every draw, redraw and refusal, in `validator_out/control_draws.jsonl`.

**The edits themselves, per arm.** For every accepted candidate `compare-arms` reports its structure (layers, kinds,
column counts, α, delta counts) from `spec.json` and its magnitude from `patch.vlp`: changed elements, columns
touched, and the relative Frobenius change of the whole tensor and of the edited columns. Both files are checked
against the sha256 in the sealed candidate record. This shows whether the two arms searched comparable regions of
the envelope; it does not by itself show the control distribution is matched to the agent's choices.

**Authenticated inputs only.** `commit-nominees` and `compare-arms` take their arms from the protocol, not the
caller: in the campaign exactly the agent root then the control root, and in a dry run two distinct dry roots.
Each arm's record is read by a subprocess under that root's own key and must report its own root. `compare-arms`
refuses unless each arm's sealed confirm matches `NOMINEES.json` and each held-out record was run against that
commitment (its sha256 is in every held-out record, including FAILED and INCOMPLETE_RUNTIME ones).

**Effect sizes, not only labels.** Each held-out record keeps the per-prompt rep8 of base and nominee. `compare-arms`
reports, on the same held-out prompts, each arm's wins, losses, sign-test p and guards, and, when both arms have a
nominee, the paired per-prompt rep8 difference between the two nominees (median, and the count of prompts each is
lower on). This difference is descriptive: it carries no significance claim.

**Not overclaiming.** One campaign per arm is one sample of each search procedure. The comparison is preliminary
evidence about this pilot, not a success rate, and it says "reduces repetition as measured", never better reasoning.
`compare-arms` writes that caveat into its record.

**The last design change.** r4 is the final expansion of S3-P1. After it: integrate, dry-run, review, freeze both
arms together, run. Any further idea is a later study.

**The scope.** This amendment changes no WSP-001 numerical-conformance, artifact-reproduction or execution-fidelity
claim.

## Review 5 fixes, before the freeze (2026-11-09): the real-mode launch path

The fifth review (an independent reviewer, of the dry run 10 snapshot `b2c7783f`) **blocked the freeze**. Every
fix below is to the campaign lifecycle. None changes the scientific design: the envelope, budgets (12 accepted
candidates per arm), distributions, guards, rules and verdicts are unchanged. They are fixed by the owner's decision
of 2026-11-09 (all findings in one bundle; agent model pinned to `claude-opus-5-5`).

**B1, the blocker: the real agent arm could not run.** The harness refuses `S3P1_ROOT` naming the agent root (the
agent root is selected by leaving it unset), yet its own sandbox re-entry and the cap fallback named it. Every harness
call on the real agent root would have exited at import. Dry runs could not see it: they never touch the real root.
- **The protection stays.** Naming the agent root, or an alias of it, is still refused at import. The re-entry
  (`sandbox_child_env`) and the launcher (`select_root`) now select the agent root the one permitted way, by leaving
  the variable unset.
- **The rehearsal, `validator/rehearse.py`, closes the gap that hid it.** It runs the real-mode launch path on
  disposable mirrors (`~/chris-models/wsp001/s3p1-rehearsal-a` .. `-d`).
  - Each mirror holds the campaign code re-rooted, proven identical file by file except for the two root paths, by a
    canonical hash.
  - Each is frozen by its own `freeze.py`, and launched by its own `launch.py` with the campaign's `python3`.
  - A deterministic stub stands in for the agent CLI. It issues the agent's allowed harness command exactly, and the
    calls must reach the sandboxed harness on the agent root.
  - It then checks the terminal records, the real-mode validator chain, and that neither campaign root was touched.
  - Before dry run 11, the rehearsal was shown to catch B1: with the bug re-injected, the harness calls fail.

  The scenarios are set out under "Review 6 fixes" below. What the rehearsal does not cover:
  - the real agent: the stub stands in for it;
  - the launcher's own pre-launch model resolution, which runs against the stub. The installed CLI is resolved by a
    separate real call;
  - the held-out tier on the real sealed set, which is never run before the campaign. That tier is exercised by the
    dry run, and its real-mode gates by the rehearsal.
- **The freeze requires it.** `freeze.py` refuses unless the dry-run and rehearsal reports both passed every check
  and their canonical code identity is exactly the code being frozen.

**C1: an arm that ends without its own finish is an operational failure, never a scientific outcome.** Terminal
records (sealed, `state/finished.json`) now carry a kind:
- `finished`: the arm called `finish` itself.
- `stopped_at_cap`: the 6 h cap (r3, unchanged): the fixed rule runs on what was completed.
- `interrupted`: anything else, such as the agent session ending without `finish`, a crash or exception, the
  launcher being interrupted, or the session not running as the pinned model.
  - When the launcher is stopped by SIGTERM, SIGHUP or SIGINT, or raises, it kills the session's process group
    before writing the record.
  - A launcher killed outright (SIGKILL, power loss) cannot do that. The experimenter then runs the pre-registered
    `launch.py seal-interrupted ROOT REASON`. Using the session's pidfile, it is refused while a launcher still
    lives, and otherwise kills any orphaned session first (review 6).
  - The launch should run under tmux, so that a closed terminal does not stop it.

For an `interrupted` arm, `confirm` seals **ARM INCOMPLETE**:
- no evaluation and no nominee;
- it is never reported as "no nominee";
- its ledger and candidates are preserved;
- its held-out tier refuses to run.

**The rule for the other arm, fixed now and the same whichever arm is affected:** an incomplete arm neither blocks
nor unlocks the other. The other arm's own confirm, commitment and held-out tier run exactly as they would otherwise.
`compare-arms` then reports the comparison as INCOMPLETE, with no paired effect. An incomplete campaign is not
re-run under this freeze.

**C2: the median.** `compare-arms` reports the ordinary median: for an even count, the mean of the two middle
values. Dry run 10 reported 0.219, the upper of two values; their median is 0.110.

**C3: one authenticated comparison.**
- `commit-nominees` and `compare-arms` are freeze-checked.
- In the campaign the comparison is written only to `validator/COMPARE_ARMS.json`, once, and only after every
  nominated arm has a held-out result.
- It is sealed, and it records the freeze manifest's sha256 and the seals of the exact confirm and held-out records it
  was computed from.
- It lists which fields are authenticated: everything except the agent session's transcript-derived effort.

**C4: the agent model is pinned, with no fallback.**
- The launcher passes `--model claude-opus-5-5`, and the manifest records the model.
- Before launching, one tool-less call checks that the model resolves to itself in the installed CLI: in the init
  event, in every message and in the usage. Otherwise the launch is refused.
- During the run, the session's init event is checked as soon as it appears, and a session that starts as any other
  model is killed at once.
- The session's model identity is sealed in `validator_out/session_identity.json`. `confirm` will not nominate on the
  agent arm without a sealed record that the session ran as the pinned model throughout. Without one, the arm is
  ARM INCOMPLETE.

**N1: the control's interpreter.** `random.Random`'s streams are interpreter-specific.
- The control runner refuses any interpreter but the frozen venv's.
- It logs that interpreter's version as the first line of its draw log.
- The manifest pins the sha256 of the interpreter's launcher, its libpython (where `_random` is built in) and its
  `random.py` (review 6: the launcher alone is a 50 KB stub), beside the venv's Python, numpy and tokenizers
  versions.

**Also recorded:**
- **Revision labels:** the records now name r4.
- **MAX_DRAWS:** the control's hard stop on redraws is 200, and is frozen. It is effectively unreachable: the largest
  possible draw is exactly at the cap, and only a refusal of an in-envelope draw causes a redraw.
- **The ledger is authenticated.** Its effort fields are HMAC-sealed per entry, with the chain verified.
- **Draw log:** the control's draw log stays in its own root's `validator_out/` and is not part of the comparison
  record.
- **Order and concurrency:** the arms run one after the other, never at the same time (process, not code), so that
  they do not compete for the machine during the agent's 6 h.

## Review 6 fixes, before the freeze (2026-11-09): one launch, one record

The sixth review (an independent reviewer, of the dry run 11 snapshot `632ea3cd`) **blocked the freeze** again.
The owner's decisions (2026-11-09):
- every code finding is fixed in one bundle;
- the control gets one retry of a failed step, as the agent can;
- a long real-CLI probe of the model-identity check is run before the freeze.

As before, the envelope, budgets, distributions, guards, rules and verdicts are unchanged.

**BLOCK-1: the agent arm launches once.** Before this fix, a second `launch.py run` was possible and overwrote the
sealed session-identity record. That had three consequences:
- After a crash, the experimenter could have chosen between sealing the arm incomplete and launching again, which
  is a selective unlock.
- A recorded model mismatch could have been erased.
- `run` would even have accepted the control root.

Now:
- `run` refuses any root but the agent arm's, and any agent root already used: a launch claim, transcript,
  identity record, ledger entry or terminal record means the root has been used.
- The launch is claimed exclusively (`validator_out/launched.json`, O_EXCL) before the session starts.
- The identity record is written once (O_EXCL) and bound to the transcript's sha256.
- `confirm` checks that binding.
- A crash is recovered only with `seal-interrupted`, never by launching again.

**CONCERN-2: the launcher's death.**
- The launcher handles SIGTERM, SIGHUP and SIGINT: it kills the session's process group and seals the arm.
- It records the session in `validator_out/agent_session.pid`.
- `seal-interrupted` refuses while the launcher lives, and kills an orphaned session (a SIGKILLed launcher) before it
  seals.

**CONCERN-3: a short control is not a finished one.**
- The control ends with the harness's `finish` only when it has its full budget of 12 accepted candidates.
- Anything short of that is sealed INTERRUPTED, whether an exception or MAX_DRAWS.

**The control's retry (owner's decision).** A failed compile or evaluate is retried once, as the agent may retry.
Each attempt is logged in the draw log and the ledger.

**CONCERN-4: the rehearsal covers every way the agent arm can end, one mirror each.** The launcher and the agent's
harness calls run under the campaign's own `python3`, which the manifest pins (`launcher_python`); the launcher
refuses any other.

| Mirror | Scenario | What it checks |
|---|---|---|
| (a) | SIGTERM to the launcher mid-session | The session is killed and the arm sealed INTERRUPTED. A second launch, a launch on another root, and a launch under another interpreter are all refused, and none of them writes anything. The control's recovery seal. The real-mode validator chain on two incomplete arms. |
| (b) | SIGKILL to the launcher | Recovery is refused while the launcher lives. Once it is dead, recovery kills the orphaned session, then seals the arm. |
| (c) | A session that starts as another model | It is killed before any harness call, and the arm is sealed INTERRUPTED. |
| (d) | The complete path | The session runs analyze, propose, compile, evaluate and finish through the sandbox, and its identity is sealed pinned. Real-mode `confirm` evaluates and applies the fixed rule. The control refuses an S3P1_* environment and a non-venv interpreter, and is then sealed INTERRUPTED. `commit-nominees` records both outcomes. The stub's tiny edit ends NO NOMINEE, so the held-out gates for a nominated arm and `compare-arms` waiting on a nominated arm's result were not exercised in real mode (review 7, C2); they are exercised in dry mode (dry run, nominee gate and held-out steps) and were read in real mode by the reviewer. The `stopped_at_cap` terminal is likewise exercised by neither (review 7, C3). |

**CONCERN-6: the interpreter pin** now covers libpython and `random.py` (see N1 above).

**"complete" means complete.** `compare-arms` labels a comparison complete only when every nominated arm's
held-out tier reached a scientific verdict. A FAILED or INCOMPLETE_RUNTIME held-out run makes it INCOMPLETE, with no
paired effect.

**CONCERN-5: the model-identity check over a long session (owner's decision: measure it first).** One real session
was run on a disposable mirror (`~/chris-models/wsp001/s3p1-longprobe/`), with the installed CLI (2.1.319), the
launcher's exact flags and `--model claude-opus-5-5`.
- **The session:** 16.6 minutes of real harness work: info, two tensors, two analyze calls, propose, compile, two
  evaluations, results and finish.
- **What it reported:** 34 assistant messages and the result's model usage, all `claude-opus-5-5`, with no auxiliary
  model. The strict check passed.
- **What else it recorded:** one rate-limit event. Over 6 h an API error is plausible, and the CLI records one as an
  assistant message whose model is `<synthetic>`, which no model wrote. Such messages are now counted and recorded
  (`synthetic_messages`), never read as another model.
- **What still fails the check:** any other model identity, in the init event, a message or the usage. That makes
  the arm ARM INCOMPLETE.
- **What it cannot show:** one 17-minute session does not establish what a 6 h session reports. The residual risk
  is that the CLI uses an auxiliary model, for example for compaction. It fails safe: the arm becomes ARM INCOMPLETE,
  with no unrecoverable false result.

**Review 7 brief, report integrity.** The freeze no longer accepts a dry-run or rehearsal report on `all_pass` and the canonical code identity alone (a synthetic pre-test placeholder satisfied both). `freeze.require_report` now also requires a uuid run identity, a non-empty step list in which every step passed, no `code_changed_during_run`, and, for the campaign's own freeze, raw file bytes equal to the files being frozen. The manifest records each report's run id, step count and file sha256. These rules reject placeholders and mismatches; they cannot prove authorship. Authenticity rests on the reviewed snapshot: the report and its full log are in the snapshot, and the post-freeze check requires the snapshot's report sha256 to equal the one in FREEZE.json. Rehearsal pre-tests run against a synthetic dry-run report, which is accepted only inside a mirror's freeze and is archived before dry run 12 builds the real one.

## Review 7 fixes

Review 7 (snapshot `f440d40b`, dry run 12 103/103, rehearsal `71dd1caf` 57/57) returned BLOCK on one finding, and the
experimenter required one further invariant. Both are fixed under the no-change boundary's demonstrated-blocker exception;
nothing else changed.

**B1. A confirm that could not finish blocked the other arm.** An arm that ended `finished` or `stopped_at_cap` without a
base screen evaluation (the README requires `evaluate base` first), or with an evaluation record sealed before its NLL
phase completed (a sealed record with no `summary`, left by a crash or the wall cap, which the harness then refuses to
redo), made `confirm` raise instead of sealing an outcome. `commit-nominees` then refused for want of that arm's
`confirm.json`, so the other arm's held-out tier could never run, contradicting the frozen rule that an incomplete arm
neither blocks nor unlocks the other. Now a missing base screen, or one without a summary, is ARM INCOMPLETE with that
reason; a candidate whose evaluation has no summary is treated as never evaluated (the existing rule for an unevaluated
candidate) and listed in the confirm record under `evaluation_unfinished`. Integrity failures still raise, and evidence is never downgraded: the harness logs `ok` for an evaluation only after its record and summary are sealed, so confirm first requires every evaluation the sealed ledger records as completed to be on disk, sealed, bound and summarised, and otherwise raises INTEGRITY FAILURE (a deleted or altered record cannot become ARM INCOMPLETE). A crash inside
confirm's own long phase writes no `confirm.json` and confirm can be re-run (its records are overwritten; decoding is
greedy). Dry-run steps exercise both directions on the dry root, deleted or altered completed records (INTEGRITY FAILURE) and genuinely unfinished ones (ARM INCOMPLETE, simulated by masking the ledger's completed set in-process), and restore its records byte for byte.

**Launcher interpreter enforced at the freeze.** The freeze pins the interpreter it runs under as the launcher, and the
launcher refuses any other; a first freeze draft run under the venv pinned the wrong one. Since the freeze is one-shot, a
wrong-interpreter freeze would have bricked the campaign. `freeze.py` now refuses, before computing or writing anything,
unless it runs under `LAUNCHER_PYTHON` (`/Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12`) and `python3`
on PATH (what the agent's harness calls run, review 7 N1) resolves to the same interpreter, in both draft and freeze
modes. A `freeze` must also write `validator/FREEZE.json`, the only path `verify` reads (review 7 N4). Rehearsal steps
show both refusals write nothing.

**Claude Code auto-update (review 7 C1).** `"autoUpdates": false` in `~/.claude.json` was already set and was not honoured: the CLI installed 2.1.321 at 19:43 during dry run 12 (`autoUpdatesProtectedForNative` is set for this native install). The freeze pins `claude --version` and every validator step re-checks it, so an update never changes evidence; it makes every later step refuse. A running session keeps the binary it started with (an update installs a new file under `versions/` and repoints the symlink). The shared installation is not locked (other Claude Code sessions use it; the experimenter's decision). Instead the campaign is to run a campaign-private, read-only copy of 2.1.321, selected explicitly by the launcher and pinned by its executable sha256 (`abc9feee…`), with `DISABLE_AUTOUPDATER=1` as defence in depth only. That is an operational code change, reviewed and retested separately after review 8 and before the freeze; until it qualifies, the existing fail-closed version check governs. Executable identity must match the freeze before launch and for every step that runs it. If it changes and the campaign cannot proceed, the interruption is recorded under the existing rules with all evidence preserved; the executable selection is never changed mid-campaign (no symlink repointing), and no new agent launch or extra search opportunity is given under that freeze.

**Procedures (review 7 C1, operational note).** Before the freeze and for the whole campaign (about 17 h): `DISABLE_AUTOUPDATER=1` in the campaign shell, the
pinned executable's identity checked before each step; mains power, `caffeinate
-dimsu`, machine otherwise quiet, and the `pmset -g log` for each step's window kept with the evidence. `launch.py probe`
is never run after the freeze (review 7 N2).

## Review 8 fixes

Review 8 (snapshot `91f6c0c0`: dry run 13 110/110, rehearsal `9eac59bf` 59/59) found that review 7's fixes held, and returned BLOCK on two findings with one cause. The harness's trusted parent decided what a command was from its literal first argument, while the sandboxed child's parser skips a `--`. Both are fixed under the demonstrated-blocker exception.

**BLOCKER 2 (present since before review 5).** The agent may run `python3 harness.py …`, and could run `python3 harness.py -- analyze x.py`. The parent sends `analyze` to the strict sandbox only when its first argument is literally `analyze`. So this command went to the ordinary harness sandbox, which can read the seal key and write state, and the child's parser still ran `analyze`: the agent's own script, inside that sandbox. The agent could have forged sealed records.

The fix has three parts:
- The trusted parent now refuses, and logs as `noncanonical-argv`, any command line whose first argument is not a literal subcommand, or that contains `--` anywhere. That refusal happens before any child runs.
- `cmd_analyze` inside the harness sandbox always refuses. It is defence in depth, so the agent's code can never run where the key is readable, whatever the dispatch.
- The agent's README now says the command comes first and that `--` is not accepted.

**BLOCKER 1 (introduced by the review 7 fix).** The ledger cross-check found completed evaluations by `argv[1]`:
- `evaluate -- c03` logged ok with `argv[1] == "--"`, which produced a false INTEGRITY FAILURE. That would block the other arm.
- `-- evaluate base` escaped the check entirely.

Such command lines are now refused before parsing, and `ledgered_evaluations` counts only an exact `["evaluate", cid]`.

Dry-run steps cover:
- both refusals and their ledger record;
- that no script ran;
- the in-sandbox `analyze` refusal;
- `evaluate -- c02` and `-- evaluate base`;
- the exact-shape rule.

**Accepted limitation (review 8 NOTE 3).** An evaluation killed after its summary is sealed but before the parent logs `ok` is never ledgered. A later deletion of that record would read as "never evaluated". The window is the harness's last few statements.

## Review 9 and the executable pin

Review 9 (snapshot `3d714203`: dry run 14 117/117, rehearsal `f2293944` 59/59) returned PASS WITH NOTES.

**Review 9 findings:**
- Both review-8 blockers are closed. The reviewer enumerated 13,330 argv shapes that pass the canonical test, under both interpreters. Every one dispatched to `argv[0]`.
- `ledgered_evaluations` matches what the harness logs.
- The refusal logging keeps the sealed chain sound.

**Recorded, not changed.** Two MINOR notes concern dry-run probe strength only:
- The bypass marker is written to a relative path.
- The `evaluate -- c02` step asserts the refusal text, not the record's absence.

Neither is a blocker, so neither is changed before the freeze.

**The executable pin (operational fix, the user's decision of 2026-11-09).** The shared `~/.local/bin/claude` symlink is moved by other sessions' auto-updates:
- It moved mid-run in dry run 12.
- It moved again at 02:45:12 GMT during dry run 14, to 2.1.322. Rehearsal `f2293944` therefore ran on 2.1.322.

The agent CLI is now a campaign-private copy of Claude Code 2.1.321:
- **Location:** `/Users/christopherhay/chris-models/wsp001/s3p1-cli/claude-2.1.321`. The file and its directory are both mode 0555. The signature is intact.
- **Selection:** `launch.py` selects it by that absolute path (`CLI`) and pins it by sha256 (`CLI_SHA256 = abc9feee…cd3c`). There is no PATH lookup and no symlink, and the shared install is never touched.
- **Identity:** `cli_identity()` requires a regular file reached through no symlink, a non-writable copy and directory, and the pinned sha256.

**Where identity is checked.** It is checked at each point the CLI is used:
- **The freeze:** the manifest records `claude_cli_path`, `claude_cli_sha256` and `--version`. The freeze is refused if the copy is not intact.
- **The launcher's verify:** before the launch is claimed, and before the pre-launch model resolution. Both refuse and write nothing.
- **Immediately before the session's exec.** A failure here starts no session. The arm is sealed INTERRUPTED with the cause.
- **After the session ends.** The session identity record now carries `executable: {path, pinned_sha256, sha256_before, sha256_after, intact, violation}`.

**What confirm does with it.** Confirm requires `intact` and `sha256_before == sha256_after == pinned == manifest`. Anything else is ARM INCOMPLETE with cause `executable_identity_violation`, even if the agent called finish. There is no relaunch.

`DISABLE_AUTOUPDATER=1` is set in the CLI's environment as defence in depth only.

**One consequential correction.** `freeze.verify` used to check `claude --version` for every caller. A CLI change would therefore have blocked confirm and the control arm too, the B1 class of failure. The CLI check now runs for the launcher only (`verify(check_cli=False)` in `validate.py` and `control_arm.py`). Neither ever runs the CLI, and confirm reads the sealed before/after record instead.

**Rehearsal.** Each mirror's pinned CLI is its own read-only stub at the mirror's spelling of the path. The mirror's `launch.py` pins it by the stub's own sha256. That literal is canonicalised like the roots, as `<CLI_SHA256>` and `<CLI_DIR>`. A decoy `claude` goes first on PATH in every mirror call, and the rehearsal requires that it never runs.

New rehearsal steps:
- **Resolution:** the pinned model resolves in the campaign's own private copy, checked by path and sha.
- **Shared symlink:** the private copy is used whatever the shared symlink now points to; its target is recorded.
- **Tampering (scenario a):** altered bytes, a writable copy, or a symlink to identical bytes at the pinned path each refuse the launch, writing nothing. The copy is then restored exactly.
- **Scenario d:** the session ran the pinned path, intact before and after.
- **Scenario e:** the CLI changes before the exec. No session starts, the arm is INTERRUPTED with the cause, confirm returns ARM INCOMPLETE `executable_identity_violation`, and a relaunch is refused.
- **Scenario f:** the CLI changes mid-session, and the agent still finishes. The hashes differ, confirm returns ARM INCOMPLETE `executable_identity_violation`, and a relaunch is refused.

## Review 10 and the evidence fixes

Review 10 (independent, of bundle `reviewed/7f11cd00…` against `reviewed/3d714203…`) returned **PASS WITH NOTES**: no blockers, no majors, five MINOR findings. The user chose to fix findings 2 and 3 and to correct the wording for 4 and 5 before any freeze (option B, 2026-11-10). The reviewed bundle and its erratum stay unchanged.

**Finding 1 (evidence wording).** `power-README.txt` in `reviewed/7f11cd00…` wrongly called scenario d a real-CLI session. It is corrected by `reviewed/7f11cd002a404fc8875762cde942540f.ERRATUM.txt`, read-only, beside the bundle.

**Finding 2 (fixed: an unreadable or vanishing copy).** `cli_identity()` no longer raises on a filesystem error. An absent, vanishing or unreadable copy becomes a recorded problem, so the launcher always seals `executable_identity_violation` with the session identity, rather than failing before the record is written.
- Before the launch claim, a missing or unreadable copy refuses the launch with the cause, writing nothing (rehearsal scenario a).
- During the session, a removed copy (scenario g) or an unreadable one (scenario h) is sealed as the violation; confirm is ARM INCOMPLETE; there is no relaunch.

**Finding 3 (fixed, as defence in depth: metadata checkpoints).** The sha256 stays the authoritative content check. Beside it the launcher now records the copy's metadata (device, inode, size, mode, mtime, ctime):
- at the pre-exec identity check, where the bytes are hashed through one open descriptor of the very file at the path, its device and inode checked against the path before and after hashing;
- right after the exec (`Popen` returns only once the child has exec'd);
- after the session.

The record gains `metadata_before`, `metadata_at_exec` and `metadata_after`. Intact needs equal hashes and equal metadata at every checkpoint, and confirm checks the metadata equality itself as well as `intact`. Scenario i changes only the copy's metadata mid-session (a chmod round trip, identical bytes): only the metadata catches it, and the arm is ARM INCOMPLETE. A change between the pre-exec check and the exec cannot be timed in a scenario, so the decision is checked on synthetic checkpoints.

Running the binary does not alter its metadata: its ctime has stayed at its creation time (04:30:27Z) through the rehearsal's real resolution call and every `--version` since. Equal metadata is not proof of equal bytes.

**What the checkpoints do and do not guarantee.** They detect a change *at* a checkpoint. They do not bind the running process to the hashed bytes between checkpoints: macOS has no `fexecve`, and a malicious concurrent process could swap the file and restore it, metadata included, between two checkpoints. The threat model is unchanged: an auto-updater moving the shared install, which never touches the private path. Against that threat the private copy and these checks are sufficient. Against a deliberate concurrent attacker they are not, and they are not claimed to be.

**Finding 4 (fixed: a step that could not fail).** The shared-symlink step compared the shared target with the private path, which can never be equal. It now requires:
- that the campaign's resolution ran the private copy, by its sha and the pinned `--version`;
- that the shared symlink resolves to a binary with a different sha.

This step therefore depends on the shared install having moved away from 2.1.321, as it has since 02:45:12Z on 2026-11-10.

**What the rehearsal does not show.** No real Claude Code agent session has run from the private copy before the campaign. The real copy has run only for the tool-less model resolution and for `--version`. Every agent session in the rehearsal, scenario d included, is the deterministic stand-in. The first real agent session from the private copy is the campaign's own.

**Finding 5 (wording: a corrupt copy before the launch claim).** If the copy is found not intact *before* the launch claim, the launch is refused and nothing is written: no launch claim, no session, no terminal record. That is a refused launch, not ARM INCOMPLETE. The arm has not started, so restoring the exact pinned bytes and launching is a first launch, not a relaunch. Once the claim is written, any identity change is ARM INCOMPLETE with `executable_identity_violation`, and there is no relaunch.
- **Restore source:** a second read-only copy, `/Users/christopherhay/chris-models/wsp001/s3p1-cli-recovery/claude-2.1.321`, with the same sha256 `abc9feee…cd3c`, recorded in its `SHA256SUMS`.
- **Not a fallback:** it is a recovery artifact only. No code references it, the launcher never selects it, and a restore is a manual copy whose result must hash to the pin.

**Recorded, not changed.** `freeze.py`'s two `--version` calls run without `DISABLE_AUTOUPDATER=1`, which is trivial since the variable is defence in depth only.
