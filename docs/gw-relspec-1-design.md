# GW-RELSPEC-1: does a learned window transformation select *which* relation is output? (design draft r2)

**Status: DRAFT r2, design only.** Nothing is frozen. Under the owner's ruling of 2026-11-22, no model
inference, eligibility screening or confirmation-set selection takes place until r2 is independently
reviewed and a stage GO is given. The only work done so far is the tokenizer-only feasibility check in §6
(`scripts/gwrelspec_feasibility.py`, `output/gw-relspec-1/feasibility-01/`).

How r2 differs from r1, following the second review on 2026-11-22:

- **Claim narrowed to H1a.** H4 is dropped as a rival hypothesis.
- **Primary test.** The double dissociation is now the primary test.
- **Matching.** Controls are potency-matched with a coherence condition. Whitened matching is gone.
- **Domain.** Airport is the provisional domain, with fallbacks and rejection criteria frozen in advance.
- **Populations.** No topping up after eligibility is seen.
- The r1 text is superseded but recoverable from this document's history.

## 1. Claim (H1a) and what it leaves out

**H1a.** At Gemma 3 4B IT layer 4, the state of the relation-template window (slots 2–3) carries a signal
that *selects which attribute of the named entity is output*. Different learned window transformations,
applied to the same entity's same source state, select different attributes of that entity.

What H1a does **not** cover:

- **Where the entity is bound.** The subject tokens are never edited, so the entity can reach the readout
  from them directly.
- **Whether the model stores relations as explicit vectors.** Aligned local geometry remains possible.
- **Whether the window signal is "relational" rather than a template-token signal.** At L4 the two are the
  same thing; the arms that probe it are descriptive (§3).

**Rival H2 (generic displacement).** Any comparably potent perturbation of slots 2–3 disrupts the source
relation, and the model falls back to some salient attribute. Under H2 the attribute that comes out does
not depend on *which* transformation was applied.

The discriminating prediction is:

- under H1a, Δ_code yields the code and Δ_country yields the country, from the same state;
- under H2, the output does not track the transformation.

## 2. Construction

For relation pair (s → t) and fit set F:

- Δ_t = meanF h(e, t) − meanF h(e, s), per slot 2 and 3, at L4. The source state is h(Y, s).
- The relations are a source s and two targets: t1 = **airport code** and t2 = **host country**.
- Windows, verified model-free (§6):
  - A2: ", the X Y";
  - A3: "'s X Y";
  - X Y is one of " airport code", " host country", " opening year" or " city served". Each phrase is exactly
    2 tokens, and slots 2 and 3 differ pairwise between all of them.
- The information rule is carried over from GW-ELEMENT-1 and extended:
  - Δ_t1 and Δ_t2 use fit entities only;
  - no arm for target Y uses Y's t1 or t2 state;
  - potency calibration uses development entities only (§4).

## 3. Arms (per target × phrasing)

| Arm | Slot 2–3 state | Role |
|---|---|---|
| ID | h(Y,s) | identity; must be bit-exact |
| S1, S2 | natural h(Y,t1), h(Y,t2) | reference ceilings; analysis only |
| **C-code** | h(Y,s) + Δ_t1 | primary |
| **C-country** | h(Y,s) + Δ_t2 | primary |
| **G-cov** | h(Y,s) + g, where g ~ N(0, Σ_s) is drawn per slot and potency-matched; K = 20 draws | primary null (H2) |
| **G-swap** | h(Y,s) + Δ_t1 with its slot-2/slot-3 components exchanged, potency-matched | primary null: same vector content, wrong position structure |
| **E1, E2** | h(Y,s) + meanF[h(e,N_i) − h(e,s)] for two neutral templates N_i, potency-matched | secondary: erasure |
| M, C-lex, D-swap | as in r1 | **descriptive only**: whether the window carries entity content. Never a gate, never a negative control |
| P2, P3, X-ph | as in r1 | descriptive |

Notes on the arms:

- **Σ_s** is used only to give the noise a natural shape. With n ≈ 60 samples it has rank ≤ 59, so its
  matching role is replaced by potency matching (§4).
- **G-swap** replaces r1's W-ent. W-ent at scale 1 was simply the plain donor swap, and it lay in the sample
  span.
- **The neutral templates N_i** are rejected in development if their natural top-1 is t1 or t2 for more
  than 5% of development entities.

## 4. Potency matching and coherence (development only)

- **Potency.** For each null arm, the scale σ is set on development entities so that the median drop in
  lp(r_s(Y)) (the source answer) equals that of C-code, and separately that of C-country. Each null is
  therefore run at two calibrated scales, matched to each C arm. KL is reported but not used to match (it is
  dominated by the top tokens; Test 2 audit §1).
- **Coherence.** An outcome counts toward a hypothesis only when the top-1 token falls in a *domain class*:
  - an airport-code token (any of the 680 pool codes);
  - a country first token;
  - a year or digit token;
  - a city first token.

  Any other top-1 is classed as **incoherent**. A null arm that is mostly incoherent shows disruption, not
  selection. It is reported, and it neither supports nor rejects H2.
- **Draws.** Results are averaged over the K draws within each entity before bootstrapping. Draw index and
  entity are resampled together.

## 5. Verdict (thresholds provisional; frozen from development before confirmation selection)

**Primary.** Each condition is an intersection-union test over both phrasings and both matched scales; no
maxima are taken.

1. **Dissociation, code.**
   - C-code's top-1 = Y's code, lower 95% bound ≥ 0.70;
   - C-code's top-1 = Y's country, upper bound ≤ 0.10.
2. **Dissociation, country.**
   - C-country's top-1 = Y's country, lower bound ≥ 0.70;
   - C-country's top-1 = Y's code, upper bound ≤ 0.10.
3. **Paired selection.** Per entity, the code share under C-code minus under C-country, and the country
   share under C-country minus under C-code: each has a paired lower bound ≥ 0.50.
4. **Null arms do not select.** For G-cov and G-swap at each calibrated scale:
   - Y's code share ≤ 0.20 and Y's country share ≤ 0.20 (upper bounds);
   - the coherent-outcome share is ≥ 0.30. Otherwise the null is **inert/incoherent**, and the verdict is
     *inconclusive: null not informative*.

Pre-stated readings:

- **Pass:** supports H1a against H2 for these nulls.
- **Fail on 1 or 2 only:** the construction does not transfer to this domain. This is no test of H1a.
- **Fail on 3 with 1 and 2 passing:** unlikely but possible, because the bounds are not strictly implied.
  It is reported as *non-selective: both C arms produce both attributes*, and the primary verdict fails.
- **Fail on 4, with a coherent null selecting the code or country:** supports H2.
- Secondary and descriptive outcomes never rescue a primary failure.

**Power.** All arms run in development. A simulation of the full conjunction at the frozen confirmation n
uses the development values. If power for a true H1a is below 0.8, n is increased before freeze.
Thresholds are never relaxed.

## 6. Domain: airports (provisional), from the model-free feasibility

The data source is OurAirports, which is public domain. Its sha256 values are recorded in
`feasibility-01/feasibility.json`. Filter: large and medium airports with scheduled service and a 3-letter
IATA code, giving 3,245 airports.

| Check | Result |
|---|---|
| Relation phrases are 2 tokens; slots 2 and 3 differ pairwise | all four phrases: yes |
| " IATA code" | 3 tokens, so rejected; " airport code" is used instead |
| Code is a single token | 692 of 3,245. Multi-token codes share first pieces (`▁Y` 149, `▁K` 119, `▁B` 117, …), so first-token scoring is unusable for them |
| Pool: single-token code, no code or country echo in either phrasing | **680** (280 large, 400 medium); all first tokens unique |
| Code derivable from the spelling of the name or city (recorded rule, `feasibility-02`) | prefix of a word 191; letters in order within one word 227; neither 262 (102 large) |
| ~~Pool excluding derivable codes: 491~~ | **withdrawn**: the 189/491 figures came from an unrecorded ad-hoc command (review r2, B3); superseded by the strata above |
| Country first-token collisions | ▁United (UK/US), ▁South (3), ▁New (2), ▁Saint (2) |
| "City served" echoed in the airport name | 417 of 680 |
| Opening year | **not in OurAirports**; there is no model-free ground truth |

Decisions to freeze before any model run:

1. **Pool.** *Open (review r2, B3).* Either keep all 680 with derivability as a pre-registered stratum and require a pass in the "neither" stratum, or drop the shortcut claim. The r2 rule (prefix only) did not remove the shortcut.
2. **Country cap.** No country may exceed 15% of any split. That cap binds only for the US.
3. **Country scoring.** First token, except for the collision groups. Those are scored by greedy
   continuation up to 3 tokens against a frozen alias set (e.g. "United States" / "United States of America"
   / "USA"). The alias set is written before any model run.
4. **Source relation, in frozen fallback order.** The source relation must be known well enough that the
   *source* state is a real "s" state. The owner flagged opening year as a risk.
   - **First: opening year.** Needs a separately sourced ground-truth list, documented and frozen before
     development. Rejected if development natural accuracy is < 0.50.
   - **Second: city served.** Restricted to entities without city echo, which leaves 196 non-derivable
     entities before country capping. That may be too few (see the split below). Rejected on the same 0.50
     rule.
   - **If both are rejected:** fall back to language → ISO 639-1 code (source: speaker count is unsuitable;
     a source relation is still to be found model-free), or reject the domain.
   - The order and the rejection criteria are frozen now and recorded. No swap after any confirmation
     outcome is seen.
5. **Split.** Fit / development / confirmation, assigned by salted hash over the frozen pool before any model
   run.
   - The confirmation size is frozen as ⌈n_min / (r_dev × 0.8)⌉, where r_dev is the development eligibility
     rate and n_min is the eligible count required by the power simulation.
   - There are no additions after the sealed natural readout. Below n_min the verdict is *insufficient*.
6. **Eligibility.** A two-phase sealed run:
   - the natural readouts (s, t1, t2);
   - a hashed eligibility record from the frozen parser, requiring all three correct;
   - the arms, run on eligible entities only.

**Exclusions.** No airport was ever intervened on in any GW experiment. Country *names* appear as answers
here and were subjects in Tests 1–3. This is disclosed as answer-vocabulary overlap, not entity reuse.

**Ground-truth caveat.** IATA codes and countries come from OurAirports. Natural correctness is judged
against that source, plus the frozen alias set for countries.

## 7. Stages, each needing its own GO

| Stage | Description | Status |
|---|---|---|
| 0 | model-free feasibility (this document, §6) | done |
| 1 | source the opening-year list; freeze the pool, alias set, split salt, fallback order and N templates | needs GO |
| 2 | development: natural run on fit and development only, Δ capture, potency calibration, all arms, power simulation, threshold freeze | needs GO |
| 3 | protocol freeze, then the sealed two-phase confirmation run | needs GO |

## 8. What this design cannot show

- It cannot show where the entity is bound, or whether the window signal is relational rather than
  template-token (§1).
- Its scope is one layer (L4) and two phrasings. A pass rejects only the tested nulls.
- It does not reinterpret or extend GW-ELEMENT-1 `confirm-01`.
