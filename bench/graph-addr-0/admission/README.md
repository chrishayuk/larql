# GQ3 admission sentences — candidates for review (model-free, not frozen)

- `ADMISSION-review-rules.md` — rules, written before any review.
- `build_admission.py` → `admission_candidates.json` (12 carriers, 5 sentences for each of borders, driving
  side and national anthem), `admission_review_sheet.json` (27 items, shuffled, seed 20261121) with its hidden
  key, `admission_check.json` / `.txt` (coverage and token table).
- `admit_admission.py` — applies the rules to `admission_review_A.json` and `admission_review_B.json`
  (dry-run on synthetic ratings, which were deleted).

**Coverage.** All 128 allowed countries, and all 37 allowed GW-V2 training subjects, have at least one value
for each of the three admission relations. Anthem and driving side are single-valued for all 37.

**Borders is a problem.** The annotation (Wikidata "shares border with") includes maritime borders: Saint
Lucia's only listed neighbour is Venezuela. "One of the countries that borders X is" then presupposes
something odd for island states, and the snapshot cannot tell land from maritime borders.

**Proposed handling.** Build every country's reference from the same admitted sentences: the carriers plus
the anthem and driving-side sentences. Leave borders out for all 24 countries unless the owner wants it, in
which case the 24 would have to be chosen among countries with a land border, checked from another source.
The same sentences and the same count for every country; no evaluated-relation prompt is used.

**Token table.** Five carriers end at the subject (zero tokens after it); the others end 5 to 10 tokens
later. Driving-side sentences end in " the" or ":", anthem and borders in " is", ":" or " including".
Carrier final tokens are ordinary words that no evaluated sentence ends with.
