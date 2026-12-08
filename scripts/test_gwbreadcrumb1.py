"""GW-BREADCRUMB-1: eligibility, donor assignment, scoring and the decision rule."""
import collections
import random
import unittest

import gwbreadcrumb1 as bc

LOCATED, IN = bc.PREFIX
CANDIDATES = {900, 901, 902}


def region(code, country, length=7, stratum="fresh", tokens=None):
    return {"code": code, "country": country, "length": length, "stratum": stratum,
            "tokens": tokens or [1000 + sum(map(ord, country))]}


def reference_assign(regions, eligible):
    """Independent, deliberately plain re-statement of the assignment rule."""
    live = {r["code"]: r for r in regions if r["code"] in eligible}
    order = sorted((c for c in live if live[c]["stratum"] == "fresh"), key=bc.rank)
    with_c = []
    for a in order:
        ranked = sorted((c for c in live if c != a and live[c]["length"] == live[a]["length"]),
                        key=lambda c: bc.rank(a, c))
        c_donor = None
        for c in ranked:
            if live[c]["country"] == live[a]["country"]:
                c_donor = c
                break
        if c_donor is not None:
            with_c.append((a, ranked, c_donor))
    cap = int(bc.B_COUNTRY_SHARE * len(with_c))
    uses, country_uses, rows = {}, {}, []
    for a, ranked, c_donor in with_c:
        for b in ranked:
            country = live[b]["country"]
            if country == live[a]["country"]:
                continue
            if set(live[b]["tokens"]) & set(live[a]["tokens"]):
                continue
            if uses.get(b, 0) >= bc.B_REUSE or country_uses.get(country, 0) >= cap:
                continue
            uses[b] = uses.get(b, 0) + 1
            country_uses[country] = country_uses.get(country, 0) + 1
            rows.append((a, b, c_donor))
            break
    return rows, cap


def population(seed, countries=60, per_country=6):
    rng = random.Random(seed)
    regions = []
    for c in range(countries):
        for i in range(rng.randint(1, per_country)):
            regions.append(region(f"C{c:02d}.{i}", f"C{c:02d}", length=rng.choice([6, 7, 8]),
                                  stratum=rng.choice(["fresh", "fresh", "exposed", "pool"]),
                                  tokens=[2000 + c] if c % 9 else [1999]))
    return regions


class Eligibility(unittest.TestCase):
    def test_the_country_must_follow_the_prefix_after_at_least_one_token(self):
        own = {900}
        self.assertEqual(bc.path_length([LOCATED, IN, 5, 6, 900], own, CANDIDATES), 2)
        self.assertEqual(bc.path_length([LOCATED, IN, 5, 900], own, CANDIDATES), 1)
        # The immediate-token exclusion.
        self.assertIsNone(bc.path_length([LOCATED, IN, 900], own, CANDIDATES))
        # Another country comes first.
        self.assertIsNone(bc.path_length([LOCATED, IN, 5, 901, 900], own, CANDIDATES))
        # No prefix; no country at all; country beyond the horizon.
        self.assertIsNone(bc.path_length([7, IN, 5, 900], own, CANDIDATES))
        self.assertIsNone(bc.path_length([LOCATED, IN, 5, 6], own, CANDIDATES))
        self.assertIsNone(bc.path_length([LOCATED, IN] + [5] * 12 + [900], own, CANDIDATES))
        self.assertEqual(bc.path_length([LOCATED, IN] + [5] * 11 + [900], own, CANDIDATES), 11)


class Assignment(unittest.TestCase):
    def test_it_equals_an_independent_implementation_on_random_populations(self):
        for seed in range(12):
            regions = population(seed)
            rng = random.Random(100 + seed)
            eligible = {r["code"] for r in regions if rng.random() < 0.6}
            got = bc.assign(regions, eligible)
            rows, cap = reference_assign(regions, eligible)
            with self.subTest(seed=seed):
                self.assertEqual([(r["target"], r["b"], r["c"]) for r in got["cohort"]], rows)
                self.assertEqual(got["counts"]["b_country_cap"], cap)

    def test_it_does_not_depend_on_the_order_regions_are_given_in(self):
        regions = population(3)
        eligible = {r["code"] for r in regions}
        shuffled = regions[:]
        random.Random(9).shuffle(shuffled)
        self.assertEqual(bc.assign(regions, eligible), bc.assign(shuffled, eligible))

    def test_every_row_obeys_the_rules_and_the_caps(self):
        regions = population(5, countries=80)
        by_code = {r["code"]: r for r in regions}
        eligible = {r["code"] for r in regions}
        out = bc.assign(regions, eligible)
        cap = out["counts"]["b_country_cap"]
        self.assertEqual(cap, int(bc.B_COUNTRY_SHARE * out["counts"]["candidate_targets"]))
        uses, country_uses = collections.Counter(), collections.Counter()
        for row in out["cohort"]:
            a, b, c = by_code[row["target"]], by_code[row["b"]], by_code[row["c"]]
            self.assertEqual(a["stratum"], "fresh")
            self.assertEqual({a["length"]}, {b["length"], c["length"]})
            self.assertNotEqual(a["country"], b["country"])
            self.assertFalse(set(a["tokens"]) & set(b["tokens"]))
            self.assertEqual(a["country"], c["country"])
            self.assertNotEqual(a["code"], c["code"])
            uses[b["code"]] += 1
            country_uses[b["country"]] += 1
        self.assertLessEqual(max(uses.values()), bc.B_REUSE)
        self.assertLessEqual(max(country_uses.values()), cap)
        self.assertEqual(out["counts"]["b_donors"], len(uses))
        self.assertEqual(out["counts"]["b_countries"], len(country_uses))

    def test_a_region_that_is_not_eligible_is_neither_target_nor_donor(self):
        regions = [region("A.1", "A"), region("A.2", "A"), region("B.1", "B"),
                   region("B.2", "B")]
        out = bc.assign(regions, {"A.1", "A.2", "B.1"})
        used = {v for row in out["cohort"] for v in (row["target"], row["b"], row["c"])}
        self.assertNotIn("B.2", used)

    def test_targets_without_a_donor_are_excluded_and_counted(self):
        regions = ([region("A.1", "A"), region("A.2", "A"), region("L.1", "L"),
                    region("X.1", "X", length=9), region("X.2", "X", length=9)]
                   + [region(f"D{i}.1", f"D{i}", stratum="exposed") for i in range(12)])
        out = bc.assign(regions, {r["code"] for r in regions})
        # L.1 has no same-country partner; X.* have one but no other-country donor of length 9.
        self.assertEqual(out["excluded"]["no_same_country_donor"], 1)
        self.assertEqual(out["counts"]["candidate_targets"], 4)
        # The cap is int(0.10 * 4) = 0, so no B can be assigned at all.
        self.assertEqual(out["counts"]["b_country_cap"], 0)
        self.assertEqual(out["excluded"]["no_other_country_donor"], 4)
        self.assertEqual((out["cohort"], out["feasible"]), ([], False))

    def test_exposed_and_pool_regions_are_donors_only(self):
        regions = population(7)
        out = bc.assign(regions, {r["code"] for r in regions})
        fresh = {r["code"] for r in regions if r["stratum"] == "fresh"}
        self.assertTrue(all(row["target"] in fresh for row in out["cohort"]))
        self.assertTrue({row["b_stratum"] for row in out["cohort"]} - {"fresh"})

    def test_feasibility_needs_all_three_counts(self):
        regions = []
        for c in range(40):                               # 40 countries x 4 fresh regions
            regions += [region(f"T{c}.{i}", f"T{c}") for i in range(4)]
        few = regions + [region(f"D{c}.{i}", f"D{c}", stratum="pool")
                         for c in range(3) for i in range(1)]
        self.assertTrue(bc.assign(regions, {r["code"] for r in regions})["feasible"])
        small = [r for r in regions if int(r["country"][1:]) < 30]
        out = bc.assign(small, {r["code"] for r in small})    # 30 target countries < C_MIN
        self.assertEqual((out["counts"]["target_countries"] < bc.C_MIN, out["feasible"]),
                         (True, False))
        self.assertIsInstance(bc.assign(few, {r["code"] for r in few})["feasible"], bool)


class Scoring(unittest.TestCase):
    def test_the_four_outcomes(self):
        self.assertEqual(bc.classify(900, {900}, {901}, CANDIDATES), "target")
        self.assertEqual(bc.classify(901, {900}, {901}, CANDIDATES), "donor")
        self.assertEqual(bc.classify(902, {900}, {901}, CANDIDATES), "other_country")
        self.assertEqual(bc.classify(5, {900}, {901}, CANDIDATES), "none")
        with self.assertRaisesRegex(ValueError, "share a token"):
            bc.classify(900, {900}, {900, 901}, CANDIDATES)


def rows(n=120, t_in="donor", k_in="target", t_0="target", k_0="target", every=1):
    """n targets in 40 target and 30 donor countries; `every` thins the T-in effect."""
    return [{"target_country": f"T{i % 40}", "b_country": f"D{(i * 7) % 30}",
             "T-in": t_in if i % every == 0 else "target", "K-in": k_in,
             "T-0": t_0, "K-0": k_0} for i in range(n)]


class Decision(unittest.TestCase):
    def test_a_clean_redirection_at_the_later_address_holds_s_in_and_p(self):
        out = bc.decide(rows())
        self.assertEqual({k: v["holds"] for k, v in out.items()},
                         {"G1-in": True, "G1-0": True, "S-in": True, "S-0": False,
                          "P": True, "P'": False})
        self.assertEqual((out["S-in"]["contrast"], out["P"]["contrast"]), (1.0, 1.0))

    def test_a_failed_gate_is_never_overridden_by_a_passing_bound(self):
        # Redirection is total, but the same-country transplant at " in" destroys the answer.
        out = bc.decide(rows(k_in="none"))
        self.assertFalse(out["G1-in"]["holds"])
        self.assertGreater(out["S-in"]["lower"], bc.DELTA)
        self.assertIsNone(out["S-in"]["holds"])
        self.assertIsNone(out["P"]["holds"])
        self.assertIsNone(out["P'"]["holds"])
        self.assertIs(out["S-0"]["holds"], False)          # its own gate passed; it is read

    def test_each_gate_blocks_its_own_address_and_both_block_the_comparison(self):
        out = bc.decide(rows(t_in="target", t_0="donor", k_0="other_country"))
        self.assertTrue(out["G1-in"]["holds"])
        self.assertFalse(out["G1-0"]["holds"])
        self.assertIs(out["S-in"]["holds"], False)
        self.assertIsNone(out["S-0"]["holds"])
        self.assertIsNone(out["P"]["holds"])
        self.assertGreater(out["P'"]["lower"], bc.DELTA)
        self.assertIsNone(out["P'"]["holds"])

    def test_the_gate_is_a_floor_on_target_retention(self):
        mixed = rows(n=100)
        for i, row in enumerate(mixed):                    # 69% retained at " in"
            row["K-in"] = "target" if i % 100 < 69 else "none"
        self.assertFalse(bc.decide(mixed)["G1-in"]["holds"])
        for i, row in enumerate(mixed):                    # 70% retained
            row["K-in"] = "target" if i % 10 < 7 else "none"
        self.assertTrue(bc.decide(mixed)["G1-in"]["holds"])

    def test_only_the_donors_country_counts_as_redirection(self):
        # The answer changes in every row, to some other country: damage, not redirection.
        out = bc.decide(rows(t_in="other_country"))
        self.assertEqual(out["S-in"]["contrast"], 0.0)
        self.assertIs(out["S-in"]["holds"], False)

    def test_the_k_arm_is_subtracted_and_both_addresses_can_redirect(self):
        out = bc.decide(rows(t_0="donor"))
        self.assertEqual({k: out[k]["holds"] for k in ("S-in", "S-0", "P", "P'")},
                         {"S-in": True, "S-0": True, "P": False, "P'": False})
        chance = bc.decide(rows(k_in="donor"))             # K names the donor's country too
        self.assertEqual(chance["S-in"]["contrast"], 0.0)

    def test_a_weak_effect_has_a_bound_under_the_margin(self):
        out = bc.decide(rows(every=4))                     # 25% redirected
        self.assertAlmostEqual(out["S-in"]["contrast"], 0.25)
        self.assertLess(out["S-in"]["lower"], bc.DELTA)
        self.assertIs(out["S-in"]["holds"], False)

    def test_an_unknown_outcome_is_refused(self):
        bad = rows()
        bad[0]["T-in"] = "Brazil"
        with self.assertRaisesRegex(ValueError, "four categories"):
            bc.decide(bad)


if __name__ == "__main__":
    unittest.main()
