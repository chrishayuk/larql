# GW-SG-CONSTRUCT-1 — confirmation population

**Status:** frozen 2026-11-14, before any model run, and then put through a
natural-only census. **The fixed cohort did not qualify**: see
[gw-sg-construct-1-census.md](gw-sg-construct-1-census.md). Nothing below was
changed after the census.
**Design:** [gw-sg-construct-1.md](gw-sg-construct-1.md), a draft.

## Rule

A subject is eligible when all of these hold:

1. It is an independent UN member in the pinned source.
2. It is not a GW-V2 subject in any split. That excludes all 74: the 30
   GW-SG-BRIDGE-1B held-out subjects and the 44 GW-V2 train subjects the
   design reserves for construction and selection.
3. The source gives exactly one capital.
4. The source gives exactly one language.
5. For each of the four prompts (capital and language, canonical and question
   templates) the answer tokenizes after the prompt without retokenizing it.
6. The capital's and the language's first answer tokens differ.
7. It is not a country the SG causal arc was discovered on (Austria, Denmark,
   France, Germany, Italy, Japan, Norway, Vietnam) or replicated on (Finland,
   Greece, Russia, Sweden, Thailand, Türkiye).

Rules 3 to 5 are GW-V2's, restricted to the two relations used; GW-V2 also
required a single currency, which this design does not use. Rule 7 was
approved on 2026-11-14: an operator-derived mechanism should not be confirmed
on the countries its sites were found and replicated on. Poland, Portugal and
Spain, drawn for the SG replication and dropped at its precheck before any
causal measurement, are retained.

Source: the pinned `mledoze/countries` file (commit `c8015eeb…`,
`sha256:99b85dda…61ba8`). Tokenizer: the container's
(`sha256:4667f208…d795`). The builder checks both.

## Inventory

| | Subjects |
|---|---:|
| Countries in the source | 250 |
| Independent UN members | 194 |
| of which GW-V2 subjects | 74 |
| Outside GW-V2 | 120 |
| excluded: language or capital not single-valued | 76 |
| excluded: SG discovery or replication country (otherwise eligible) | 12 |
| excluded: tokenizer boundary, or shared first answer token | 0 |
| **Eligible** | **32** |

Every country is listed in the manifest with every reason that applies.

## Exposure ledger

Independent of GW-V2 and of SG causal discovery and replication. Not
research-naive.

| Prior population | Eligible subjects in it |
|---|---:|
| GW-0, the early discovery population (GW-0 to GW-KEY-1) | 26 |
| GW-CAR-1B, capital prompts only | 6 |
| SG precheck only (also in GW-0) | 3 |
| None | 0 |

## Frozen split and donor map

Subjects are ranked by `sha256([seed, country id])` with seed
`larql-gwsgconstruct1-confirmation-split-v1`: the first 15 are validation,
the next 15 test, the last 2 an unexecuted reserve. The entity donor of a
subject is the next subject in rank order within its split, cyclically, for
every relation and template.

| Split | Subjects |
|---|---|
| validation | Bulgaria, Brazil, Brunei, Bhutan, Chile, Cuba, Egypt, Micronesia, Ghana, Iran, Cambodia, Mexico, Panama, Poland, Tunisia |
| test | Bahamas, China, Algeria, Ecuador, Croatia, Hungary, Indonesia, Jordan, South Korea, Nigeria, Netherlands, Portugal, Qatar, Romania, Ukraine |
| reserve | Bangladesh, Spain |

The manifest hash was recorded in the experiment registry before the census
ran.

## Other rules, recorded and not applied

| Rule | Eligible |
|---|---:|
| without the SG exclusion | 44 |
| also excluding the three SG precheck-only countries | 29 |
| also excluding every GW-0 subject | 6 |

## Files

- Builder: `scripts/gwsgconstruct1_population.py` (`build`; `check` refuses
  unless the committed manifest is byte-for-byte what the builder writes).
- Manifest: `bench/gw-sg-construct-1/population.json`,
  `sha256:bd099fc34098d6e6c6d836390651d51497abef9a6da6dc49d7ddba57365b55e2`.
- Tests: `scripts/test_gwsgconstruct1_population.py`, including one
  regression test per excluded identity.

The pinned source file is not in the repository. The SG country sets are
recorded in the builder by name with the hash of the file they were read from
(`semantic_graph/results/sg_rep2_entity_precheck.json` in
`chrishayuk/chris-experiments`, `sha256:02226183…0e4fc2`).
