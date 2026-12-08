"""GW-SG-BRIDGE-1 classification, eligibility, bounds and gates on simulated outcomes."""
import math
import unittest

import numpy as np

import gwsgbridge1_analysis as analysis
import gwsgbridge1_population as population
from test_gwsgbridge1_population import synthetic

DRAWS = 2000
OTHER = [9, 9, 9]
SEPARABLE = {"R": "rel", "E": "own", "X": "rel", "P": "other", "Z": "other"}


def number(subject: str) -> int:
    return int(subject[1:])


def simulate(records, behaviour, natural_miss=()):
    """Continuations per arm. `behaviour[arm]` is a label, or a function of the record."""
    natural = {r["edge_id"]: list(r["candidates"]["own"]) + [5] for r in records}
    for edge in natural_miss:
        natural[edge] = OTHER
    outcomes = {}
    for arm, rule in behaviour.items():
        outcomes[arm] = {}
        for record in records:
            label = rule(record) if callable(rule) else rule
            outcomes[arm][record["edge_id"]] = (
                OTHER if label == "other" else list(record["candidates"][label]) + [5])
    return natural, outcomes


def run(behaviour, natural_miss=(), records=None, draws=DRAWS):
    records = records or population.build(synthetic())
    natural, outcomes = simulate(records, {**SEPARABLE, **behaviour}, natural_miss)
    eligible = analysis.eligibility(records, natural)
    by_split = {s: analysis.adjudicate(records, eligible, outcomes, s, draws=draws)
                for s in analysis.HELD_OUT}
    return by_split, analysis.summarize(by_split)


def naive_lower(values, split, stream, draws=DRAWS):
    """An independent one-contrast bound: equal-sized clusters, plain means."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng([analysis.SEED, analysis.HELD_OUT.index(split), stream])
    point = values.mean()
    means = np.array([values[rng.integers(0, len(values), len(values))].mean()
                      for _ in range(draws)])
    se = means.std(ddof=1)
    t = np.sort((means - point) / se)
    critical = max(t[math.ceil(0.95 * draws) - 1], 0.0)
    return point - critical * se, se


def some_subjects(count, label, otherwise):
    return lambda record: label if number(record["subject"]) < count else otherwise


class Matching(unittest.TestCase):
    def test_a_candidate_matches_only_as_an_exact_prefix(self):
        self.assertTrue(analysis.matches([4, 5, 6], (4, 5)))
        self.assertFalse(analysis.matches([4, 6, 5], (4, 5)))
        self.assertFalse(analysis.matches([4], (4, 5)))


class Eligibility(unittest.TestCase):
    def setUp(self):
        self.records = population.build(synthetic())
        self.target = next(r for r in self.records if r["edge_id"] == "v03-capital-canonical")

    def test_donor_arms_need_the_donor_prompt_and_the_controls_do_not(self):
        natural, _ = simulate(self.records, {}, natural_miss=[self.target["donors"]["E"]])
        entry = analysis.eligibility(self.records, natural)[self.target["edge_id"]]
        self.assertEqual(entry, {"P": True, "Z": True, "R": True, "E": False, "X": True})
        natural, _ = simulate(self.records, {}, natural_miss=[self.target["donors"]["R"]])
        entry = analysis.eligibility(self.records, natural)[self.target["edge_id"]]
        self.assertEqual(entry, {"P": True, "Z": True, "R": False, "E": True, "X": True})
        natural, _ = simulate(self.records, {}, natural_miss=[self.target["edge_id"]])
        entry = analysis.eligibility(self.records, natural)[self.target["edge_id"]]
        self.assertFalse(any(entry.values()))

    def test_a_contrast_keeps_only_rows_eligible_for_both_of_its_arms(self):
        full, _ = run({})
        rows = full["validation"]["contrasts"]["C-R"]["coverage"]["eligible_rows"]
        # C-R compares arm R with arm E; this row's E donor is naturally wrong.
        by_split, _ = run({}, natural_miss=[self.target["donors"]["E"]], records=self.records)
        after = by_split["validation"]["contrasts"]["C-R"]["coverage"]["eligible_rows"]
        self.assertLess(after, rows)
        missed = self.target["donors"]["E"]
        expected = rows - sum(
            1 for r in self.records if r["split"] == "validation"
            and missed in (r["edge_id"], r["donors"]["R"], r["donors"]["E"]))
        self.assertEqual(after, expected)


class Coverage(unittest.TestCase):
    def setUp(self):
        self.records = population.build(synthetic())  # 90 S-X rows per split

    def cover(self, rows_per_relation, subjects_per_relation):
        subjects, relations = [], []
        for relation in ("capital", "currency", "language"):
            for i in range(rows_per_relation):
                subjects.append(f"s{i % subjects_per_relation}")
                relations.append(relation)
        return analysis.coverage(self.records, "test", "S-X", subjects, relations)

    def test_the_row_floor_is_sixty_percent_inclusive(self):
        self.assertTrue(self.cover(18, 10)["sufficient"])   # 54 of 90
        subjects = [f"s{i % 10}" for i in range(53)]
        relations = (["capital"] * 18 + ["currency"] * 18 + ["language"] * 17)
        self.assertFalse(
            analysis.coverage(self.records, "test", "S-X", subjects, relations)["sufficient"])

    def test_the_subject_floor_is_ten(self):
        self.assertTrue(self.cover(30, 10)["sufficient"])
        self.assertFalse(self.cover(30, 9)["sufficient"])

    def test_every_relation_needs_eight_subjects(self):
        subjects = [f"s{i}" for i in range(10)] * 9
        relations = ["capital"] * 30 + ["currency"] * 30 + ["language"] * 30
        self.assertTrue(
            analysis.coverage(self.records, "test", "S-X", subjects, relations)["sufficient"])
        exactly = [f"s{i % 8}" for i in range(30)]
        subjects = [f"s{i % 10}" for i in range(60)] + exactly
        self.assertTrue(
            analysis.coverage(self.records, "test", "S-X", subjects, relations)["sufficient"])
        thin = [f"s{i % 7}" for i in range(30)]
        subjects = [f"s{i % 10}" for i in range(60)] + thin
        self.assertFalse(
            analysis.coverage(self.records, "test", "S-X", subjects, relations)["sufficient"])


    def test_a_relation_with_no_eligible_row_still_counts_against_the_floor(self):
        subjects = [f"s{i % 10}" for i in range(60)]
        relations = ["capital"] * 30 + ["currency"] * 30
        cover = analysis.coverage(self.records, "test", "S-X", subjects, relations)
        self.assertEqual(cover["subjects_by_relation"]["language"], 0)
        self.assertFalse(cover["sufficient"])

    def test_the_denominator_is_the_scoring_set_not_the_split(self):
        shared = {("t03", "capital"): [42, 7], ("t04", "capital"): [42, 7]}
        records = population.build(synthetic(answers=shared))
        in_set = sum(r["sets"]["S-X"] for r in records if r["split"] == "test")
        self.assertLess(in_set, 90)
        cover = analysis.coverage(records, "test", "S-X", ["s0"], ["capital"])
        self.assertEqual(cover["set_rows"], in_set)
        self.assertEqual(analysis.coverage(records, "test", "S-R", ["s0"], ["capital"])["set_rows"],
                         90)


class ScoringSets(unittest.TestCase):
    def test_a_colliding_row_is_left_out_of_its_contrasts_whatever_it_emits(self):
        # t03 and t04 share a capital, so t03's capital rows leave S-E and S-X.
        shared = {("t03", "capital"): [42, 7], ("t04", "capital"): [42, 7]}
        records = population.build(synthetic(answers=shared))
        excluded = {r["edge_id"] for r in records
                    if r["split"] == "test" and not r["sets"]["S-X"]}
        self.assertTrue(excluded)
        clean, _ = run({}, records=records)
        sabotage = lambda r: "own" if r["edge_id"] in excluded else "rel"
        dirty, summary = run({"R": sabotage, "X": sabotage}, records=records)
        for name in ("C-R", "C-X1", "C-X2"):
            self.assertEqual(dirty["test"]["contrasts"][name]["point"],
                             clean["test"]["contrasts"][name]["point"])
            self.assertEqual(dirty["test"]["contrasts"][name]["coverage"]["eligible_rows"],
                             90 - len(excluded))
        self.assertEqual(summary["G-R"], "pass")


class Bounds(unittest.TestCase):
    def values(self, count, donor=False):
        """C-R per cluster in sorted-subject order; donor clusters are shifted by one."""
        return [1.0 if number_ < count else 0.0
                for number_ in ((np.arange(15) - 1) % 15 if donor else np.arange(15))]

    def test_a_moderate_effect_has_a_bound_below_its_point_and_is_underpowered(self):
        by_split, summary = run({"R": some_subjects(5, "rel", "own")})
        for split in analysis.HELD_OUT:
            contrast = by_split[split]["contrasts"]["C-R"]
            self.assertAlmostEqual(contrast["point"], 5 / 15)
            target, target_se = naive_lower(self.values(5), split, analysis.TARGET_STREAM)
            donor, donor_se = naive_lower(self.values(5, donor=True), split,
                                          analysis.DONOR_STREAM)
            self.assertAlmostEqual(contrast["lower"], min(target, donor), places=12)
            for stream, bound, se in zip(by_split[split]["bootstrap"],
                                         (target, donor), (target_se, donor_se)):
                self.assertAlmostEqual(stream["lower"][0], bound, places=12)
                self.assertAlmostEqual(stream["se"][0], se, places=12)
            self.assertLess(contrast["lower"], analysis.DELTA)
            self.assertGreater(contrast["lower"], 0.01)
            self.assertEqual(contrast["verdict"], "underpowered_fail")
            self.assertFalse(contrast["degenerate"])
        self.assertEqual(summary["G-R"], "underpowered_fail")

    def test_a_second_live_contrast_widens_the_family_bound(self):
        # Two contrasts vary on different subjects, so the simultaneous
        # critical value exceeds either contrast's own.
        by_split, _ = run({"R": some_subjects(5, "rel", "own"),
                           "E": lambda r: "own" if number(r["subject"]) % 3 else "ent"})
        result = by_split["test"]
        alone, _ = naive_lower(self.values(5), "test", analysis.TARGET_STREAM)
        self.assertLess(result["bootstrap"][0]["lower"][0], alone - 1e-6)

    def test_a_large_effect_passes_with_a_bound_strictly_inside_its_point(self):
        by_split, summary = run({"R": some_subjects(13, "rel", "own")})
        contrast = by_split["test"]["contrasts"]["C-R"]
        self.assertGreater(contrast["lower"], analysis.DELTA)
        self.assertLess(contrast["lower"], contrast["point"])
        self.assertEqual(summary["G-R"], "pass")

    def test_a_point_at_or_below_the_bar_is_a_plain_fail(self):
        by_split, _ = run({"R": some_subjects(3, "rel", "own")})
        contrast = by_split["test"]["contrasts"]["C-R"]
        self.assertAlmostEqual(contrast["point"], analysis.DELTA)
        self.assertEqual(contrast["verdict"], "fail")

    def test_each_split_draws_from_its_own_stream(self):
        by_split, _ = run({"R": some_subjects(5, "rel", "own")})
        # The bound sits on a coarse lattice; the bootstrap SE does not.
        se = [by_split[s]["bootstrap"][0]["se"][0] for s in analysis.HELD_OUT]
        self.assertNotEqual(se[0], se[1])
        streams = [by_split["test"]["bootstrap"][i]["se"][0] for i in (0, 1)]
        self.assertNotEqual(streams[0], streams[1])

    def test_the_less_favourable_of_the_target_and_donor_bounds_is_taken(self):
        # Two families with different donor offsets: a subject's rows draw on
        # two donors, so an effect that follows the donor is all-or-none per
        # donor cluster and averaged per target cluster.
        records = population.build(synthetic(donor_shift={"canonical": 1, "question": 8}))
        follows_donor = lambda r: "own" if number(r["donor_subject"]) < 9 else "ent"
        by_split, _ = run({"E": follows_donor}, records=records)
        result = by_split["test"]
        k = [c[0] for c in analysis.CONTRASTS].index("C-E2")
        target, donor = (d["lower"][k] for d in result["bootstrap"])
        self.assertLess(donor, target - 0.02)
        self.assertEqual(result["contrasts"]["C-E2"]["lower"], donor)

    def test_a_zero_variance_contrast_is_flagged_and_takes_its_point(self):
        by_split, _ = run({})
        contrast = by_split["test"]["contrasts"]["C-R"]
        self.assertEqual((contrast["point"], contrast["lower"]), (1.0, 1.0))
        self.assertTrue(contrast["degenerate"])

    def test_a_bound_equal_to_a_zero_bar_does_not_pass(self):
        by_split, summary = run({"E": "other"})
        contrast = by_split["test"]["contrasts"]["C-E2"]
        self.assertEqual((contrast["point"], contrast["lower"]), (0.0, 0.0))
        self.assertEqual(contrast["verdict"], "fail")
        self.assertEqual(summary["G-E"], "fail")

    def test_the_same_seed_reproduces_the_adjudication(self):
        behaviour = {"R": some_subjects(5, "rel", "own")}
        self.assertEqual(run(behaviour)[0], run(behaviour)[0])


class Comparators(unittest.TestCase):
    def test_a_separable_carrier_passes_every_gate(self):
        _, summary = run({})
        self.assertEqual(summary, {"G-R": "pass", "G-E": "pass", "G-X": "pass"})

    def test_an_inert_carrier_fails_relation_transfer_and_preservation(self):
        by_split, summary = run({"R": "own", "E": "own", "X": "own"})
        self.assertEqual(summary, {"G-R": "fail", "G-E": "fail", "G-X": "fail"})
        self.assertEqual(by_split["test"]["contrasts"]["C-E1"]["point"], 0.0)

    def test_relation_transfer_is_measured_against_the_entity_donor_not_the_permuted_arm(self):
        # The entity donor also yields the donor relation's answer: no contrast.
        by_split, summary = run({"E": "rel"})
        self.assertEqual(by_split["test"]["contrasts"]["C-R"]["point"], 0.0)
        self.assertEqual(by_split["test"]["contrasts"]["C-X1"]["point"], 0.0)
        self.assertEqual((summary["G-R"], summary["G-X"]), ("fail", "fail"))

    def test_donor_subject_leakage_fails_entity_transfer_only(self):
        by_split, summary = run({"E": "ent"})
        self.assertEqual(by_split["test"]["contrasts"]["C-E2"]["point"], -1.0)
        self.assertEqual((summary["G-R"], summary["G-E"]), ("pass", "fail"))

    def test_a_crossed_carrier_that_follows_the_donor_subject_fails_composition(self):
        by_split, summary = run({"X": "cross"})
        self.assertEqual(by_split["test"]["contrasts"]["C-X2"]["point"], -1.0)
        self.assertEqual((summary["G-R"], summary["G-X"]), ("pass", "fail"))

    def test_a_crossed_carrier_that_leaks_the_entity_answer_is_not_composition_identity(self):
        by_split, _ = run({"X": "ent"})
        self.assertEqual(by_split["test"]["contrasts"]["C-X2"]["point"], 0.0)


class Control(unittest.TestCase):
    def test_a_permuted_carrier_that_still_answers_voids_every_gate(self):
        by_split, summary = run({"P": "rel"})
        self.assertFalse(by_split["test"]["control"]["valid"])
        self.assertEqual(set(summary.values()), {"invalid_control"})

    def test_one_subject_in_fifteen_is_enough_to_void_the_control(self):
        by_split, _ = run({"P": some_subjects(1, "rel", "other")})
        control = by_split["test"]["control"]
        self.assertLess(control["point"], analysis.CONTROL_CEILING)
        self.assertGreater(control["upper"], analysis.CONTROL_CEILING)
        self.assertFalse(control["valid"])

    def test_the_donor_subjects_answer_is_the_base_rate_reference(self):
        # More donor-subject answers than true ones: no subject-specific signal.
        mixed = lambda r: ("rel" if number(r["subject"]) < 2
                           else "cross" if number(r["subject"]) < 8 else "other")
        by_split, summary = run({"P": mixed})
        control = by_split["test"]["control"]
        self.assertAlmostEqual(control["point"], (2 - 6) / 15)
        self.assertTrue(control["valid"])
        self.assertEqual(summary["G-R"], "pass")

    def test_a_control_with_no_eligible_row_is_not_valid(self):
        records = population.build(synthetic())
        misses = [r["edge_id"] for r in records if r["split"] == "test"]
        by_split, summary = run({}, natural_miss=misses, records=records)
        self.assertEqual(by_split["test"]["control"]["reason"], "no eligible rows")
        self.assertEqual(set(summary.values()), {"invalid_control"})


class Precedence(unittest.TestCase):
    def test_the_worst_verdict_wins_and_a_fail_outranks_a_missing_verdict(self):
        self.assertEqual(analysis.worst(["pass", "insufficient_coverage"]), "insufficient_coverage")
        self.assertEqual(analysis.worst(["insufficient_coverage", "fail"]), "fail")
        self.assertEqual(analysis.worst(["insufficient_coverage", "underpowered_fail"]),
                         "underpowered_fail")
        self.assertEqual(analysis.worst(["fail", "invalid_control"]), "invalid_control")
        self.assertEqual(analysis.worst(["pass", "pass"]), "pass")

    def test_a_gate_with_a_failed_member_fails_even_if_its_other_member_lacks_coverage(self):
        # C-E1 (E against X) loses arm X's eligibility for most subjects;
        # C-E2 (E alone) keeps its coverage and fails on leakage.
        records = population.build(synthetic())
        natural, outcomes = simulate(records, {**SEPARABLE, "E": "ent"})
        eligible = analysis.eligibility(records, natural)
        for record in records:
            if record["split"] == "test" and number(record["subject"]) >= 4:
                eligible[record["edge_id"]]["X"] = False
        result = analysis.adjudicate(records, eligible, outcomes, "test", draws=DRAWS)
        self.assertEqual(result["contrasts"]["C-E1"]["verdict"], "insufficient_coverage")
        self.assertEqual(result["contrasts"]["C-E2"]["verdict"], "fail")
        self.assertEqual(result["gates"]["G-E"], "fail")

    def test_a_fail_on_one_split_outranks_missing_coverage_on_the_other(self):
        records = population.build(synthetic())
        fails_on_validation = lambda r: "own" if r["split"] == "validation" else "rel"
        misses = [r["edge_id"] for r in records
                  if r["split"] == "test" and r["relation"] == "language"
                  and number(r["subject"]) >= 7]
        by_split, summary = run({"R": fails_on_validation}, natural_miss=misses, records=records)
        self.assertEqual(by_split["validation"]["gates"]["G-R"], "fail")
        self.assertEqual(by_split["test"]["gates"]["G-R"], "insufficient_coverage")
        self.assertEqual(summary["G-R"], "fail")

    def test_a_contrast_with_no_rows_does_not_silence_the_others(self):
        records = population.build(synthetic())
        crossed = {r["donors"]["X"] for r in records if r["split"] == "test"}
        targets = {r["edge_id"] for r in records if r["split"] == "test"}
        # Make every crossed donor wrong without touching any row as a target
        # is impossible in a crossed cohort, so drop arm X eligibility directly.
        natural, outcomes = simulate(records, SEPARABLE)
        eligible = analysis.eligibility(records, natural)
        for edge in targets:
            eligible[edge]["X"] = False
        self.assertTrue(crossed <= targets)
        result = analysis.adjudicate(records, eligible, outcomes, "test", draws=DRAWS)
        self.assertEqual(result["contrasts"]["C-X1"]["verdict"], "insufficient_coverage")
        self.assertNotIn("point", result["contrasts"]["C-X1"])
        self.assertEqual(result["contrasts"]["C-E2"]["verdict"], "pass")
        self.assertEqual(result["gates"],
                         {"G-R": "pass", "G-E": "insufficient_coverage",
                          "G-X": "insufficient_coverage"})

    def test_low_natural_accuracy_is_reported_as_missing_coverage_not_a_fail(self):
        records = population.build(synthetic())
        misses = [r["edge_id"] for r in records
                  if r["split"] == "test" and r["relation"] == "language"
                  and number(r["subject"]) >= 7]
        by_split, summary = run({}, natural_miss=misses, records=records)
        self.assertTrue(by_split["test"]["control"]["valid"])
        self.assertEqual(by_split["validation"]["gates"]["G-R"], "pass")
        self.assertEqual(summary["G-R"], "insufficient_coverage")

    def test_only_held_out_splits_are_adjudicated(self):
        records = population.build(synthetic())
        natural, outcomes = simulate(records, SEPARABLE)
        with self.assertRaises(ValueError):
            analysis.adjudicate(records, analysis.eligibility(records, natural), outcomes, "train")


class Secondary(unittest.TestCase):
    def test_rates_and_permuted_contrasts_are_reported_per_arm(self):
        records = population.build(synthetic())
        natural, outcomes = simulate(records, SEPARABLE)
        report = analysis.secondary(records, analysis.eligibility(records, natural),
                                    outcomes, "test")
        self.assertEqual(report["rates_on_S-X"]["R"]["rel"], 1.0)
        self.assertEqual(report["rates_on_S-X"]["E"]["own"], 1.0)
        self.assertEqual(report["rates_on_S-X"]["P"]["own"], 0.0)
        self.assertEqual(report["permuted_control"]["rel(R)-rel(P)"]["point"], 1.0)

    def test_rows_ineligible_for_an_arm_are_left_out_of_its_rates(self):
        records = population.build(synthetic())
        wrong = [r["edge_id"] for r in records
                 if r["split"] == "test" and number(r["subject"]) < 3]
        failing = lambda r: "own" if r["edge_id"] in wrong else "rel"
        natural, outcomes = simulate(records, {**SEPARABLE, "R": failing}, natural_miss=wrong)
        report = analysis.secondary(records, analysis.eligibility(records, natural),
                                    outcomes, "test")
        self.assertEqual(report["rates_on_S-X"]["R"]["rel"], 1.0)
        self.assertLess(report["rates_on_S-X"]["R"]["rows"], 90 - len(wrong) + 1)
        self.assertEqual(report["rates_on_S-X"]["P"]["rows"], 90 - len(wrong))


if __name__ == "__main__":
    unittest.main()
