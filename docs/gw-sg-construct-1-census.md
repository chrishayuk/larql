# GW-SG-CONSTRUCT-1 — natural-only feasibility census

**Status:** run 2026-11-14 on the frozen confirmation cohort. Unmodified
prompts only: no intervention, no observer, no carrier or head value captured.
**Verdict:** the fixed cohort **does not qualify**. Validation clears every
floor; test falls below the row floor on three of the five contrasts. Per the
instruction given before the run, this is recorded as infeasibility under the
fixed rules. Nothing was changed to rescue it.
**Population:** [gw-sg-construct-1-population.md](gw-sg-construct-1-population.md).

## What was fixed before the run

- The cohort, split, reserve and entity donor map (population manifest
  `sha256:bd099fc3…55e2`, recorded in the registry first).
- The scoring rule: GW-SG-BRIDGE-1B's, unchanged. First emitted token against
  the short answer; collisions from short answers; the same three scoring
  sets.
- The qualification criterion, in `scripts/gwsgconstruct1_census.py`
  (`sha256:fa8c3018…12f6`, hashed before the run): every one of 1B's five
  contrasts, evaluated on the full-donor oracle arms R, E and X, must clear
  1B's three floors on validation and on test. The floors are 60% of
  scoring-set rows eligible, 10 of 15 subjects, and 8 subjects per relation.

That criterion was this session's choice of a fixed proxy, since
CONSTRUCT-1's own contrasts were not yet written as code. It is stricter than
those contrasts would be; see "What the criterion does and does not say".

## Natural accuracy

120 prompts, 30 executed subjects. First emitted token against the short
answer:

| Split | Relation | Canonical | Question |
|---|---|---:|---:|
| validation | capital | 12/15 | 13/15 |
| validation | language | 15/15 | 15/15 |
| test | capital | 11/15 | 12/15 |
| test | language | 13/15 | 14/15 |

105 of 120 rows are naturally correct. The fifteen misses:

| Kind | Rows | Examples |
|---|---:|---|
| Statement prompt continued as description | 6 | "The capital of Croatia is" → "a vibrant and historic city"; also Hungary, Mexico, Poland, Portugal, Romania |
| Question prompt restated before answering | 4 | "The capital of Croatia is Zagreb."; also Bahamas, Micronesia, Netherlands |
| A different name for the same answer | 5 | "Mandarin Chinese" for Chinese (2), "Bahasa Indonesia" for Indonesian, "Brasilia" for Brasília (2) |

None is a wrong fact. All are first-token formatting or naming, the same
failure that closed GW-SG-BRIDGE-1.

## Annotation collisions

Rows leaving a scoring set because two candidate answers share a first token:
none on validation; on test one row per cell from S-X and one per language
cell from S-E. Collisions are not what failed.

## Coverage

| Split | Contrast | Eligible / set rows | Fraction | Subjects | capital / language | Floors |
|---|---|---:|---:|---:|---:|---|
| validation | C-R | 45/60 | 0.75 | 14 | 13 / 14 | clear |
| validation | C-E1 | 45/60 | 0.75 | 14 | 13 / 14 | clear |
| validation | C-E2 | 50/60 | 0.83 | 15 | 13 / 15 | clear |
| validation | C-X1 | 45/60 | 0.75 | 14 | 13 / 14 | clear |
| validation | C-X2 | 50/60 | 0.83 | 15 | 14 / 14 | clear |
| test | C-R | 29/56 | 0.52 | 12 | 9 / 11 | **row floor** |
| test | C-E1 | 29/56 | 0.52 | 12 | 9 / 11 | **row floor** |
| test | C-E2 | 40/58 | 0.69 | 15 | 11 / 12 | clear |
| test | C-X1 | 29/56 | 0.52 | 12 | 9 / 11 | **row floor** |
| test | C-X2 | 37/56 | 0.66 | 14 | 12 / 12 | clear |

Rows eligible per oracle arm (target and that arm's donor both naturally
correct), of 60:

| Split | R | E | X | P (target only) |
|---|---:|---:|---:|---:|
| validation | 50 | 50 | 50 | 55 |
| test | 40 | 42 | 41 | 50 |

## Why test fails and validation does not

Test has ten naturally wrong rows against validation's five. A wrong row
costs more than itself: it is ineligible as a target, and it makes ineligible
every row that uses it as a donor. C-R, C-E1 and C-X1 each need two arms
eligible on the same row (R and E, or E and X), so one wrong donor in either
removes the row. Croatia alone is wrong on both capital templates and is
donor to its neighbour in the ranking.

## What the criterion does and does not say

It says the cohort cannot support a full replication of 1B's five contrasts
on test.

It does not say CONSTRUCT-1's own contrasts would fail. Those compare a
candidate with the permuted control, which needs only the target row correct
(50 of 60 on test), and with the single-foreign-donor oracle, which needs the
target and the X donor (41 of 60). Neither needs two donor arms jointly.
Whether the cohort would clear floors on those contrasts was not the
criterion fixed in advance, and it has not been re-scored here to find out.
Choosing that criterion now, having seen the outcome, would be exactly the
rescue the instruction rules out. It is a decision for the experiment owner,
to be made as a new, explicitly dated rule if at all.

## Not done in response

- No subject replaced from the reserve.
- No SG country reinstated.
- No change to the scoring rule, the floors, the split or the donor map.
- No alternative answer accepted for "Mandarin Chinese", "Bahasa Indonesia"
  or "Brasilia".

## Files

- Census protocol: `bench/gw-sg-construct-1/census-protocol.json`.
- Runner: `crates/larql-demos/examples/inference/gwsgconstruct1_census.rs`.
  It attaches no observer and arms no intervention; its manifest records both
  counts as zero.
- Report: `bench/gw-sg-construct-1/census-report.json`.
- Raw continuations: `output/gw-sg-construct-1/census/` (gitignored).
