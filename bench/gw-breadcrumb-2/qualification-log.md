# GW-BREADCRUMB-2 qualification log

Qualification only, authorised by the owner on 2026-11-15. No causal arm
was run. For foreign donors, no next token, logit or continuation was
recorded: the program drops them by construction.

| Time (UTC) | Entry |
|---|---|
| 09:40–10:05 | Program written during larql-c7's BLOCK-TIME-1 quiet window, without compiling: `crates/larql-demos/examples/inference/gwbreadcrumb2_qualify.rs`. It uses the existing FFN-site carrier replacement and reads the caller-owned `RowKvState` after each run. No library change and no new intervention. |
| 10:08 | larql-c7 released the window. |
| 10:09 | Built in release mode: executable `sha256:c4bcd33dc173d02db6eb5c6d65c7af222014c3e62d0368df48153a22eb8b763e`, source `sha256:a2a3843338267710b85811af35034b0ecf528beeb8eb2c045e0b7a4405a9fe6c`. The sealed GW-BREADCRUMB-1 executables were unchanged by the build (`a9a5a923…`, `e965bf5b…`). |
| 10:09:39–10:10:44 | Run on the five declared GW-BREADCRUMB-1 spot-check targets with their sealed B donors: ZW.05, ZW.04, UZ.15, CZ.78, ET.53, under `bench/gw-breadcrumb-1/sealed-protocol.json`. Output `output/gw-breadcrumb-2/qualification/qualify-01.jsonl`, `sha256:77dbff8b3300a98a63d71b15cd5ac19923487a9db685c1d4188459dc4c4c8e58`. All checks pass on all five pairs. |

## Results

| Check | Result, 5 of 5 pairs |
|---|---|
| Q4, plan | 34 layers; no layer declares a layer scale |
| Q4, run | exactly one FFN carrier write per layer and position; no scaled write |
| Q0 | two natural runs bit-identical (every step's logit hash, every K/V row) |
| Q1, whole-position self-transplant at ` in` (34 replacements) | all landed; every step's logit hash and every K/V row at every position and layer equal to the natural run |
| Q2, whole-position self-transplant at the subject positions (2–5 positions, 68–170 replacements) | the same |
| Q3, whole-position foreign transplant at ` in` | all landed. At ` in`: layer 0 equals **both** target and donor (same token, same position); layers 1–33 equal the donor's own rows and not the target's; no layer equal to neither. Every row of every earlier position is unchanged. |
| Q3s, whole-position foreign transplant at the subject positions (W-subject) | all landed. At each subject position: layer 0 equals the **target's** row only; layers 1–33 equal the donor's only; no layer equal to neither. Every row of the four template positions before the subject is unchanged. |
| Q5, layer-0 residue at the subject positions (natural runs, target against donor) | relative L2 difference of the layer-0 keys 0.57–0.94 and values 0.87–1.73; at layer 1, for scale, keys 0.69–0.87 and values 1.09–1.46 |

**Downstream positions, counted and not checked.** In every pair, under both
Q3 and Q3s, exactly 2 of 34 layers are unchanged at every position after the
replaced ones (Q3: 128 of 136 rows changed for 4 downstream positions, for
example). The program counted these rows but did not record which layers
they were. The code implies layers 0 and 1: a position's layer-0 keys and
values depend only on its own token. Its layer-1 input depends on layer-0
attention, which reads only layer-0 keys and values. Those are identical at
` in` under Q3 and target-derived at the subject under Q3s. This is
inferred, not recorded.

## Second run: combined arm and exact downstream layers

| Time (UTC) | Entry |
|---|---|
| 10:29 | Program extended (owner's instruction, 2026-11-15): Qc1 (Q1+Q2 self-transplant in one run), Qc3 (Q3+Q3s foreign in one run, both from the donor's run through ` in`), and per-layer recording of unchanged rows at every unreplaced position after the first replaced one. Q0–Q5 unchanged. Executable `sha256:f5fc2cf09ca713f15206130b1c29ab6b597a628b8bedf5b432235cea41ceff62`, source `sha256:c355f15356c31274afd35789a64e71d66daf9de1bc844a989175c5b0af497e35`. |
| 10:30:17–10:32:12 | Same five pairs. Output `output/gw-breadcrumb-2/qualification/qualify-02.jsonl`, `sha256:62765197f62bd4022196c41cbb339cc0b8c811c8183e76bad9c004baf9476264`. Every check passes on all five pairs; Q0–Q5 reproduce the first run's outcomes. |

| Check | Result, 5 of 5 pairs |
|---|---|
| Qc1, combined self-transplant (102–204 replacements) | all landed; every step's logit hash and every K/V row equal to the natural run |
| Qc3, combined foreign transplant | all landed. Subject positions: layer 0 the target's only, layers 1–33 the donor's only. ` in`: layer 0 equal to both, layers 1–33 the donor's only. No layer equal to neither. No earlier-position mismatch. |
| Unchanged downstream layers, recorded | at **every** unreplaced position after the first replaced one, in Q3, Q3s and Qc3, the unchanged layers are exactly **{0, 1}**. That includes ` is` and ` located`, which lie between the replaced positions in Qc3. This replaces the first run's inference with a record. |

## Third run: W-subject-clamped

| Time (UTC) | Entry |
|---|---|
| 10:49 | Program extended (owner's decision, 2026-11-15): Qcl1 (clamped arm with the target as subject source, an identity) and Qcl3 (donor as subject source, with P0, P1 and P2 pinned at every layer to the target's natural carriers). Only key/value and carrier facts are kept for Qcl3. Other checks unchanged. Executable `sha256:3d9aca732ea82d21c52af99d5a6d4994732e5d4a214a917dd206f076839c0b2c`, source `sha256:cd3c6ad0412cc1dc458faa3bf4ce4a738c0dcc045b9449c75c686abca1c85f6f`. Machine load was high from other sessions (load average 36); the checks are bit-exact and unaffected by load. |
| 10:50:48–10:52:12 | Same five pairs. Output `output/gw-breadcrumb-2/qualification/qualify-03.jsonl`, `sha256:67d30953afc5f61c15eb95ca7946381244b452e47eccba5518d588c985cedafa`. Every check passes on all five pairs, including all earlier checks. |

| Check | Result, 5 of 5 pairs |
|---|---|
| Qcl1, clamped self-replay (170–272 replacements) | all landed; every step's logit hash and every K/V row equal to the natural run |
| Qcl3, clamped foreign | all landed. Subject positions: layer 0 the target's, layers 1–33 the donor's. P0, P1 and P2 equal to the target's natural rows at **every** layer. No earlier-position mismatch. Path positions (after P2): unchanged at exactly layers {0, 1}, so they read the donor-derived subject from layer 2 up. |

## Fourth run: B2, C, layer-26 provenance, coordinates, shared token

| Time (UTC) | Entry |
|---|---|
| 11:26 | Program extended (owner's decisions for r4, 2026-11-15): Q6 (literal head `[2, 818, 2891, 529]`, P0 token ` is` (563) and path beginning ` located in` (5628, 528) checked; W-in from the same-country donor C and from a second foreign donor B2, each run twice with the logit hashes and K/V rows compared in memory and not written; single-layer layer-26 provenance at P2) and Q7 (a same-country pair from the sealed regions sharing a subject token at the same position). B2 for a qualification pair: a sealed region of equal prompt length, of neither A's nor B's country, token-disjoint from both, first by `sha256(["larql-gwbreadcrumb2-qualify-b2-v1", A, candidate])`. Executable `sha256:99572ee02fa31bd27dfad867d7feacb9192a59d6207608dd085de84c1f9c9e61`, source `sha256:d8eb04aa04c42b1ced3c777b5292ced3a625dd62622bd400d7b00a36514ffb7d`. |
| 11:28:20–11:31:28 | Same five pairs. Output `output/gw-breadcrumb-2/qualification/qualify-04.jsonl`, `sha256:2dc4f0bcb76a6132fbad799118ef9c8fd24cecd24874109bb48ea1d619a0b709`. Every check passes, including all earlier checks (77 rows). Machine shared with another session's CPU-heavy diagnostic; checks are bit-exact and unaffected. |

| Check | Result, 5 of 5 pairs |
|---|---|
| Q6 coordinates | literal head, P0 ` is` and ` located in` hold for target and donor |
| Q6 W-in from C (ZW.03, ZW.07, UZ.09, CZ.79, ET.46) | landed; P2 layer 0 equal to both runs, layers 1–33 the donor's; earlier positions untouched; two runs bit-identical |
| Q6 W-in from B2 (KR.05, FI.14, AM.04, AZ.10, IR.16) | the same |
| Q6 layer-26 single-layer arm | P2 equal to the target's rows at layers 0–26; equal to the donor's at layer 27 only (and at layer 0, the shared token); layers 28–33 equal to neither, i.e. recomputed. This is now run-qualified. |
| Q7 shared subject token | Pair AZ.06 (target) / AZ.10 (donor), equal length, token shared at position 6 only. Positions 4 and 5 (different tokens): layer 0 the target's, 1–33 the donor's. Position 6 (same token, different prefix): layer 0 equal to both, 1–33 the donor's only. No sealed pair shares the first subject token. By causality such a position has an identical prefix and would equal both runs at every layer; not yet run-shown. |
