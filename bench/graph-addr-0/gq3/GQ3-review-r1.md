# Independent review of GQ3 rules r1 (2026-11-22)

Reviewer: a language model in a fresh context, read-only, asked to be adversarial. Not a person.

| # | Severity | Finding | Action in r2 |
|---|---|---|---|
| 1 | blocking | The joint test (error co-occurrence) does not test pair-specific information | Replaced by the interaction test and DP against a composite decoder (§6) |
| 2 | blocking | "Exceeds both nulls" is passed by additive difficulty | Dropped with the test; the new nulls keep both main effects |
| 3 | blocking | Per-stratum shuffles are not exchangeable; effective n is 8 | New nulls apply one whole-entity or whole-relation permutation |
| 4 | blocking | The "uninformative" threshold could never be met by N2 | Dropped with the test |
| 5 | blocking | Sentence-initial names tokenise differently (verified: 14 of 24 change length) | Spans by offsets; sentence-initial sentences reported apart with their own references |
| 6 | blocking | Held-out entities are a reference-supplied 24-way lookup | Stated plainly; 24 candidates always; no 8-way figure |
| 7 | should fix | Five carriers end with the subject, so final-position references were partly subject-token rows (verified) | Final-position references use only sentences not ending with the subject |
| 8 | should fix | Admission rows were centred by the evaluated mean | Centred by the build entities' admission mean |
| 9 | should fix | Layer selection shared the held-out sentences | Selected on build sentences by leave-one-sentence-out |
| 10 | should fix | Final-token baseline is the wrong bar at the subject position | Prefix baseline added; classifier and units pinned |
| 11 | should fix | Relation references confound frame mix | Each sentence weighted once; questions and statements also reported apart; kept as a stated limit |
| 12 | should fix | Unpinned choices | Cosine, tie-break, shuffle unit, bootstrap, candidate sets, ablation and multiplicity pinned |
| 13 | should fix | Eight entities | Per-entity values, ranges and a confusion matrix; intervals called indicative |
| 14 | minor | Borders sentence silently unused; article-taking and ambiguous names | Stated; three names excluded by a surface-form rule and the 24 redrawn |

Kept unchanged on the reviewer's advice: no fitting; the seeded model-free split; entity references disjoint
from evaluated relations and built alike for all 24; carriers-only beside all; build-only centring; strata
apart; frozen frame labels; freeze before capture; the synthetic planted test; a single run; the INSTRUMENT
exit.
