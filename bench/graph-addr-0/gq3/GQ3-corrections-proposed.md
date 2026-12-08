# GQ3 — proposed corrections after the synthetic tests and the implementation review (2026-11-22)

**Nothing is frozen.** Two required synthetic expectations failed (`synth_report.json`), and an independent
read-only review of the implementation (a language model in a fresh context) found no leak of held-out data
and no bug that corrupts a headline number, but several deviations and gaps. Each proposed correction below
needs the owner's review before it is applied. None has been applied.

## A. Method faults shown by the synthetic tests

| # | Fault | Evidence | Proposed correction |
|---|---|---|---|
| A1 | **Entity layer selection picks the token layer.** Ties at ceiling go to layer 0, so the quoted entity number is the token baseline itself | Layer 0 chosen in all seven synthetic cases; in the text-only case the quoted entity accuracy is 1.00 while layers 1–3 are at chance | Exclude layer 0 from entity selection. Quote entity results as accuracy **and** excess over DT on the same prompts. Select and quote separately for the subject and final positions |
| A2 | **Per-pair against composite decoder is blind at ceiling.** With entity and relation both decodable the composite is already at 1.00, so a pair reference cannot beat it even when a pair component is planted | DP 1.00, composite 0.99–1.00 with a planted pair component; in the frame case DP is 0.14 *below* the composite | Keep it as a descriptive comparison only. Declare it uninformative when the composite is at or above 0.95. Never read "no better" as "no pair information". The interaction test is the only pair test |

## B. Rule gaps and deviations found by the review

| # | Finding | Proposed correction |
|---|---|---|
| B1 | Carriers-only entity references are centred by the whole admission pool's mean, leaving a common offset that can pull cosines together | Centre each reference version by the build entities' mean over the same prompts it uses |
| B2 | In the subject classes, centring uses only that class's build sentences (25 non-initial, 4 initial), which the rules do not say | State it in the rules; it is the intended reading |
| B3 | Sentence-initial class: the text baseline is scored on all 7 held-out sentences, the decoder only on the 3 relations that have a reference, so the bar is too low | Score the baseline on the same 3 relations. State that six relations are unavailable in this class |
| B4 | Tie-breaking in the pair decoders uses draw order, not the alphabetical order of the rules | Use the same alphabetical tie-break everywhere |
| B5 | The reader does not check row count, layout string or hashes against the capture manifest | Add the checks; refuse on mismatch |
| B6 | An entity-by-frame effect can reach the interaction statistic, because three held-out sentences share a frame with a build sentence. In the synthetic run it came out negative, so "no false positive" there depended on the sign | Use only frame-novel held-out sentences in the interaction test (relations without a frame-novel statement and question become unavailable and are listed), and re-run the frame cases with both signs |
| B7 | "Joint" does not say which entity reference and relation candidate set it uses | All admission prompts, 9 relation candidates; state it |
| B8 | "Neutral prefix" and the pair-level answer split are undefined | Define: a prefix used by build sentences of at least two relations, or empty; a pair counts as answered when at least half of its analysed prompts match |
| B9 | Stale count: 16 of the redrawn 24 names change token length at sentence start, not 14 | Correct the text |
| B10 | The answer rule refers to alias and pattern lists that do not exist | Write the lists from the snapshot before freezing, or report the answer split as unavailable in this pilot |

## C. Synthetic cases that do not yet test what they claim

| # | Gap | Proposed correction |
|---|---|---|
| C1 | No case shows the pair decoder beating the composite, so that path is unvalidated | Add a low-signal case where entity and relation are weakly decodable |
| C2 | The text-only case's text bars are near chance, so it cannot show a decoder exploiting text | Plant a relation-predictive final token and prefix; expect decoders not to beat the bars |
| C3 | Planted entity vectors in layers above 0 are never asserted, because layer 0 is always selected | With A1 applied, assert entity accuracy at a planted layer |
| C4 | The text-only case expected entity decoding at chance, but the generator plants the name token at layer 0 | Correct the expectation: at chance in layers above 0, token-level at layer 0 |

## D. What passed and is not proposed for change

- The bank: 1,920 prompts, 21,927 token positions, projected capture 15.3 GB; spans by offsets; no excluded
  entity; no relation unavailable for the interaction test as drafted; identical on rebuild.
- No held-out leakage in centring, references or layer selection.
- The interaction test detected a planted pair component and a planted object component, and stayed null
  for nothing, additive-only and the balanced frame case. The object-sharing diagnostic separated the
  object case (positive) from the pair case (null).
- Memmap indexing matches the capture tool; the synthetic writer shares no indexing code with the reader.

## Order proposed

1. Owner reviews A–C. 2. Apply the accepted corrections to the rules (r4) and the code. 3. Re-run every
synthetic case, including the new ones. 4. A second independent implementation review. 5. Only if all
required cases pass: hashes and a freeze package for the owner. Execution stays on hold throughout.
