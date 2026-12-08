# GW-TEMPLATE-FACTORIAL Test 2: interpretation audit (post hoc)

**Status:** post hoc and model-free, written 2026-11-17 after Test 2 was executed, reported and closed. It uses only the admitted test2-02 records (output sha `fd85cf15…`), the Test 2 plan (`bdb64303…`) and the baseline plan. There is no new inference, no new selection criterion and no change to a frozen result: report `36636da9…`, result 6269 and the other-token result 6270 stand as recorded.

**Tools:**
- Script: `scripts/gwtemplate_test2_interpretation_audit.py`.
- Output: `output/gw-template-factorial/test2-interp-audit-01.json` (`77da03b4…`).
- Statistics: cluster bootstrap over target countries, 10,000 resamples, seed 20261117.
- Scale: 3,776 D and E arms. In none of them does a donor's accepted answer set overlap the target's.

**Notation:**
- Y is the target country and X' the donor country.
- r is the target's original relation and r' the other relation.
- All four classes (r(Y), r'(Y), r(X'), r'(X')) are first-token accepted sets.

## 1. What `lp_rel` measures

For a class A with accepted first tokens:

- **lp(A)** = max over a ∈ A of (logit[a] − logsumexp over the **full vocabulary**). It is the full-vocabulary log-probability of the class's best token.
- **lp_rel(A)** = lp_arm(A) − lp_natural(A). The reference is the **target's own natural run under its original relation r**.
- **KL:**
  - Both distributions are restricted and renormalised to the 325-token candidate union, which holds all capital and ISO 4217 first tokens.
  - kl_separable = KL(natural(Y, r', p) ‖ arm).
  - kl_carried = KL(natural(X', r', p) ‖ arm).

What follows from these definitions:
- lp_rel(r'(X')) is **not** a donor-transfer measure. Any successful relation switch lifts *every* country's r' answer from near-impossible to plausible. In currency→capital, a capital token rises by roughly +20 nats even with no donor information.
- KL is dominated by the top tokens of the reference. A donor-specific shift of a few nats on a token that stays about 15 nats below the winner barely moves KL. So **KL ≈ 0 to the separable reference does not show that donor information is absent.**

## 2. Separating donor-specific promotion from relation-generic promotion

Three controls, each per D arm:

- **paired D−S:** the gain of the *same* r'(X') tokens in the D arm minus their gain in the S arm. The S arm has the same target, map and layer, but its donor is Y itself.
- **separable-reference excess:** lp_arm(r'(X')) − lp_natural(Y, r', p), for D and for S. This was suggested by the larql-26 session. Its D−S difference equals paired D−S identically.
- **third-country rank:** the donor answer's gain compared with the gains of every other country's r' answers in the same arm. The expected percentile is 0.5 if the donor is not special.

**Window L1, P2+P3:**

| Direction | lp_rel r'(X') (aggregate) | S gain, same tokens | **paired D−S** | share D−S > 0 | donor percentile among third countries | lp margin r'(Y) − r'(X') | fraction toward carried |
|---|---|---|---|---|---|---|---|
| capital→currency | +3.53 | +2.97 | **+0.56 [0.09, 1.03]** | 0.61 | 0.46 [0.41, 0.52] | 18.5 | 0.01 |
| currency→capital | +21.90 | +19.77 | **+2.13 [1.77, 2.51]** | 0.89 | 0.67 [0.62, 0.72] | 15.3 | 0.07 |

Fraction toward carried = (m_sep − m_arm)/(m_sep − m_car), where m is the margin lp(r'(Y)) − lp(r'(X')). 0 means separable and 1 means carried.

- **Currency→capital:** the donor's own capital is promoted about 2.1 nats beyond the relation-generic lift. That is positive in 89% of arms, and the donor ranks above about two thirds of other countries' capitals. The P3 figure is +2.78 [2.33, 3.24].
- **Capital→currency:** donor-specific promotion is marginal. The paired D−S CI barely excludes 0, and among third countries the donor is not distinguishable (percentile 0.46).
- **E arms (same relation, different entity)** show the same source asymmetry:
  - A capital-phrase window from X' raises X''s capital by +2.28 nats (median 1.93; positive in 91% of arms) at L1 window.
  - A currency-phrase window raises X''s code by only +0.54 (positive in 58%).
- **One consistent description:** the relation window carries a weak, answer-specific donor signal. It is about 2 nats when the window is a *capital* phrase and about 0.5 nats when it is a *currency-code* phrase. That holds whether or not the relation changes.
- **The signal never wins:**
  - At L1 the target's new-relation answer leads the donor's by 15–18 nats.
  - The output sits 1–7% of the way from the separable reference toward the carried one.

**Answer to the owner's question 4:** yes. Within the successful L1 D arms the window transfers both a strong relation-selection effect and a weak donor-associated answer signal, and the donor signal is direction-dependent.
- It barely correlates with the donor's natural answer margin, the target's margins or the size of the target switch (|Spearman ρ| ≤ 0.25 at L1).
- Per-donor means vary with an SD of about 1.4–1.7 nats. This is descriptive: no null distribution for donor identity was computed.

## 3. KL by direction, phrasing, map and layer (D arms)

| Direction | Phrasing | Window L1 sep / carried | Window L16 | Word L1 | Word L16 |
|---|---|---|---|---|---|
| capital→currency | P2 | 0.08 / 19.9 | 14.8 / 19.8 | 1.37 / 15.8 | 17.5 / 21.6 |
| capital→currency | P3 | 0.01 / 16.7 | 13.8 / 19.0 | 3.27 / 5.85 | 16.6 / 20.6 |
| currency→capital | P2 | 0.00 / 15.3 | 14.4 / 24.0 | 4.83 / 14.8 | 21.2 / 31.7 |
| currency→capital | P3 | 0.00 / 15.2 | 4.93 / 15.6 | 7.50 / 16.3 | 14.8 / 25.2 |

- The separable reference is closer in **100%** of window L1 D arms in both directions.
- It is closer in 69–97% of arms in the other cells. At L16, failing arms are far from *both* references because they keep the original answer.
- **Capital→currency, P3, word, L1** is the one cell where the two references nearly meet (3.27 vs 5.85). There the output is " used", a grammatical break; donor-specific promotion (+1.56) is largest among the capital→currency cells, and the arm sits 0.43 of the way toward carried. With the relation switch failed, the output is less committed and the donor signal is relatively more visible.

## 4. Top-1 retention is not representational independence

- **What Test 2 shows:**
  - *top-1 entity retention under relation switching:* the selected answer follows the target entity;
  - near-identity to the separable reference *in the readout distribution's mass*.
- **What it does not show:** that no donor information passes through the window. Paired controls detect donor-specific promotion of +0.4 to +2.8 nats in almost every D cell, every map and both layers. It is larger for capital-phrase windows.
- **The defensible phrase:** "causal factorisation at the top-1 readout, with a weak, source-dependent donor leak".

## 5. The L16 asymmetry, descriptively

**Window, L16, D arms:**

| | capital P2 | capital P3 | currency P2 | currency P3 |
|---|---|---|---|---|
| switched / 118 | 0 | 1 | 0 | 35 |
| gain r'(Y), nats | +3.0 | +4.3 | +13.1 | +17.9 |
| original-answer change r(Y) | −0.02 | −0.11 | −0.84 | −3.05 |
| margin r'(Y) − r(Y) in arm | −14.9 | −13.8 | −14.1 | **−2.7** |
| target's natural original-answer margin | 4.84 | 5.33 | 5.45 | 5.25 |
| window tokens | 3 | 4 | 3 | 4 |

- **Direction:** a capital-phrase window at L16 still pushes capital answers up by 13–18 nats, while a currency-phrase window moves currency codes only 3–4 nats. Only currency P3 brings the competition close enough (−2.7) for some arms to cross.
- **Phrasing:** P2 and P3 differ little in the target's natural confidence (margins 5.45 vs 5.25). Phrasing changes how much the original answer is *suppressed* (−0.84 vs −3.05 nats).
  - Within currency P3, switched arms had weaker original answers (natural margin 4.64 vs 5.50).
  - The margin correlates with natural original-answer strength (Spearman ρ −0.27).
- **Window length:** P3 windows are 4 tokens and P2 windows 3. Length alone does not explain the asymmetry, because capital P3 (also 4 tokens) switches 1/118. But length is confounded with phrasing in the currency direction and cannot be excluded there.
- These are descriptions of an intervention boundary. They are not a statement about where either fact is stored.

## 6. Implications for Test 3

- **Treat relation control and donor-answer information as separate targets.** A Test 3 that reconstructs a "relation operator" from full-window states would reconstruct both:
  - the relation-selection effect, which is large and entity-independent;
  - the source-dependent donor answer signal, of about 2 nats for capital-phrase sources.

  An operator fitted to those states could look successful while partly encoding which entity the relation was taken from.
- **Score any compact reconstruction on two axes:**
  - switching: top-1 r'(Y), and the margin r'(Y) − r(Y);
  - donor leak: the paired D−S gain of r'(X') and the E-arm gain of r(X').

  The full-window L1 transplant is the reference on both, at about 0.56 / 2.13 nats of leak.
- **Asymmetry matters for design.** Capital-phrase sources are the stronger relation carriers at L16 and the leakier ones at L1. Results should be reported per direction, not pooled.
- **The test set the owner names as decisive** (a compact internal state reproducing target-specific switching) should require the switch *and* a donor leak no larger than the full-window reference. Otherwise "compact operator" and "compressed donor association" cannot be told apart.

Not done here: fitting, held-out evaluation, any new intervention, BREADCRUMB-2.
