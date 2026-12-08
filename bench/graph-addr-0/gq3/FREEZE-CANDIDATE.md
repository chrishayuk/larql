# GQ3 freeze candidate (2026-11-22) — CANDIDATE, NOT FROZEN

Prepared for the owner's review after two independent implementation reviews. **Nothing here is frozen.**
A freeze needs the owner's approval; a third reading of the round-2 changes has not been done. Model-free
throughout: no model run, no capture, no captured activation or model continuation read.

## Files a freeze would cover

| File | sha256 |
|---|---|
| `GQ3-rules-draft.md` | `55eba5d174041051568b684f2767a93d2fb64bd71021bebd31d73f25bb98d7c0` |
| `gq3_bank.json` | `4e3f03f2de077671f7e24149db9b2936e3c2473cb4b04e73f6d86100a7cbc6fb` |
| `pilot_entities.json` | `e31546eb970949d6ae23a7b78d6d332880d51b93d476a795b80f1638b49e8468` |
| `answer_tables.json` | `0f277030c652faf8a001c87f7651db7fdc35620007885cb3492c7b0e024c66a5` |
| `ANSWER-rules.md` | `b06ec7ad4a90f48bd1559fd9b6e32465ae93963bb76c95a76427d0116e06244a` |
| `score_answers.py` | `6c104d84272a686f4fd502fe4b536320a9b1b768619cc32d08b9923fdd000d3f` |
| `gq3_analysis.py` | `a9a97200632595d3297ea9eb0f445685f3cd523492ac0494ede5f6a18b01d631` |
| `gq3_timing_pilot.json` | `a92273aff1f042199e4517c84995d67f6ecf8577c3a011ffcbade28d3e477d92` |

Inputs they were built from (outside this directory):

| File | sha256 |
|---|---|
| `templates_final_v5.json` | `4a52b567c4a174bfe2b15db033ddaf34e9be73867d40b9e8d05d3504b116dce3` |
| `admitted_admission.json` | `a98fc97ee464e4f13a924b77de39ddc2afd1ac359cf4838d402b4aba8182bbf0` |
| `frames.json` | `87ea32dbdd02fbed9f2f550420b762bc301d9a22d6155ef6194aaa5c770cf223` |
| `countries_snapshot.json` | `63d22481b27bbc5cf068e0645e7fdaa4bb02fe627563577d47f886485b624e05` |

Supporting record (not part of the freeze, hashes for reference):

| File | sha256 |
|---|---|
| `build_bank.py` | `c1b273c396700eb8977f9d22fa0271c9d753c522c6d79f4f85abe5ada09c7b59` |
| `select_entities.py` | `8fc2d817ecf20c8b6243135def03a9f4ef44a327bb6c6a0c88a6be2c3f6fb7fb` |
| `bank_check.json` | `497fabada9c129ea0641ea43a98e79e29088c514a60e83df8ad343e0fefb604a` |
| `SYNTH-expectations.md` | `dc6eac7b315fd2047dd84dd1afc43c30e4a6224061d7f8eb5bd9104d2c43ac64` |
| `synth_capture.py` | `674fc077b7f26d05398acae7ea15590e37296511b84c5d309c1a3ccb4ea89062` |
| `run_synth.py` | `d83ead3ac718227972f4e92cc9a2c67be0ba576aff9d827cb0f89525323bea2c` |
| `run_synth_rates.py` | `fb4fabf3ddd66f02ef70b3ae6df87392329604e1fc25f7b7a6fbaa0f9dcb1377` |
| `synth_report.json` | `13f9ac4f128baa28ccb4da4081e71fe28e65a441b27bbeeb6e99d9071de2fe8f` |
| `synth_rates.json` | `4fe0c30ecb8d0ad07c63fd1a53c31007ec5c708e0014fa3d8919346c5ac9c52d` |
| `test_gq3_analysis.py` | `653a36163254b37979250f283cb24c76e841fb4ec2800e7816eebef688e555da` |
| `test_score_answers.py` | `9914ab678b120e17a60282a2ba1a26d83517c91ba452645638a548e8707e63ba` |
| `GQ3-review-r1.md` | `0fcd4a1e79009d0adb2a474dc6030ee8d24ee0b5271d8020d16ce8c52fbad9b8` |
| `GQ3-corrections-proposed.md` | `328747a394efff8ce648ad8a9dd98b9e881c81af5f2551e88862ca0c5149833f` |
| `GQ3-corrections-round2.md` | `18f0d44acae84181642ec54a24bb28313cf4892cda63f828965d66fd0e4174b1` |
| `IMPLEMENTATION-NOTES.md` | `ac4ae26a255b8ad5b1277f66cc2be64f89949976c445fb6c62b67304d164afa2` |

## Gates and outcomes

| Gate | Outcome |
|---|---|
| Unit tests (analysis 16, answer rule 14) | 30 pass |
| Single-run synthetic suite, required cases: A, B, C+, C-, C2+, C2-, D, E, E-low, G, F, N1, EA, B-adm, reader | all pass |
| False-positive rate of the primary decision rule, 200 seeds, at most 6 flags | A 2/200; B 1/200; C+ 1/200; C- 1/200; S 0/200 — all pass |
| Power (reported, no criterion): smallest amplitude flagged in at least 80% of runs | pair component 0.3; object component 0.3 |
| Bank: determinism, spans by offsets, exclusions | pass (`bank_check.json`); not regenerated in round 2 |
| First implementation review | no leak; findings applied in r4 |
| Second implementation review | decoding analysis sound and leak-free; findings applied in r5 (`GQ3-corrections-round2.md`) |
| Review of the round-2 changes themselves | **not done** |

## Not built (each needs the model and its own GO)

- The continuation runner for the answer run (8 greedy tokens per evaluated prompt, decoded to text).
- The timing and memory pilot on the real capture path (40 prompts; caps: 8 hours and 12 GB for the capture, 3 hours for the answer run).
- The 5% repeat of the capture.
- The analysis has not been timed at full size (34 layers, hidden 2,560).

## Open points for the owner before a freeze

See `GQ3-corrections-round2.md`, "What remains unpinned or weak", and `IMPLEMENTATION-NOTES.md`, readings 12 to 16.
