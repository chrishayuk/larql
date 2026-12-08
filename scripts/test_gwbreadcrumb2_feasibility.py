#!/usr/bin/env python3
"""Tests for the reference donor assignment in scripts/gwbreadcrumb2_feasibility.py."""
from __future__ import annotations

import collections
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gwbreadcrumb2_feasibility as f  # noqa: E402

HEAD = [2, 818, 2891, 529]


def region(code, country, subject, token):
    return {"code": code, "country_code": country, "accepted": [token],
            "token_ids": HEAD + subject + [563], "length": len(HEAD) + len(subject) + 1}


def inventory(countries=8, per_country=6):
    out, serial = [], 1000
    for i in range(countries):
        cc = f"C{i}"
        for j in range(per_country):
            serial += 1
            out.append(region(f"{cc}.{j:02d}", cc, [serial, serial + 50000], 100 + i))
    return out


class Assign(unittest.TestCase):
    def setUp(self):
        self.regions = inventory()
        self.by_code = {r["code"]: r for r in self.regions}
        self.out = f.assign(self.regions, {r["code"] for r in self.regions},
                            target_cap=20, require_b2=True)

    def test_every_row_obeys_the_rules(self):
        self.assertGreater(self.out["targets"], 0)
        for row in self.out["cohort"]:
            a = self.by_code[row["target"]]
            donors = {k: self.by_code[row[k]] for k in ("b", "b2", "c", "c2")}
            for d in donors.values():
                self.assertEqual(d["length"], a["length"])
                self.assertNotEqual(d["code"], a["code"])
                self.assertTrue(f.subject_disjoint(a, d))
            self.assertEqual(donors["c"]["country_code"], a["country_code"])
            self.assertEqual(donors["c2"]["country_code"], a["country_code"])
            self.assertNotEqual(donors["c"]["code"], donors["c2"]["code"])
            b, b2 = donors["b"], donors["b2"]
            self.assertNotEqual(b["country_code"], a["country_code"])
            self.assertNotIn(b2["country_code"], (a["country_code"], b["country_code"]))
            self.assertFalse(set(b["accepted"]) & set(a["accepted"]))
            self.assertFalse(set(b2["accepted"]) & (set(a["accepted"]) | set(b["accepted"])))

    def test_caps_count_b_and_b2_together(self):
        used, used_country = collections.Counter(), collections.Counter()
        for row in self.out["cohort"]:
            for k in ("b", "b2"):
                used[row[k]] += 1
                used_country[self.by_code[row[k]]["country_code"]] += 1
        self.assertLessEqual(max(used.values()), f.B_REUSE)
        self.assertLessEqual(max(used_country.values()), self.out["b_country_cap"])
        self.assertEqual(self.out["b_country_cap"], int(f.B_COUNTRY_SHARE * 20))

    def test_target_cap_and_balance(self):
        self.assertLessEqual(self.out["targets"], 20)
        counts = collections.Counter(row["target_country"] for row in self.out["cohort"])
        # Country-balanced: no country more than one ahead of another.
        self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)

    def test_deterministic(self):
        again = f.assign(self.regions, {r["code"] for r in self.regions},
                         target_cap=20, require_b2=True)
        self.assertEqual(again["cohort"], self.out["cohort"])

    def test_shared_subject_token_excludes_a_donor(self):
        a = region("X.01", "X", [7, 8], 1)
        c = region("X.02", "X", [7, 9], 1)            # shares position 4
        d = region("X.03", "X", [6, 9], 1)            # shares position 5 with c only
        self.assertFalse(f.subject_disjoint(a, c))
        self.assertTrue(f.subject_disjoint(a, d))

    def test_secondary_donors_are_subject_disjoint_and_never_remove_primary(self):
        # A country whose regions all share a leading subject token: primary
        # donors exist, subject-disjoint same-country donors do not.
        regions = list(self.regions)
        for j in range(6):
            regions.append(region(f"P.{j:02d}", "P", [777, 9000 + j], 999))
        eligible = {r["code"] for r in regions}
        by_code = {r["code"]: r for r in regions}
        primary = f.assign(regions, eligible, target_cap=None, require_b2=True)
        secondary = f.assign_secondary(regions, eligible, primary)
        self.assertTrue(any(r["target_country"] == "P" for r in primary["cohort"]))
        self.assertFalse(any(r["target_country"] == "P" for r in secondary["cohort"]))
        self.assertGreater(secondary["unavailable"]["no_subject_disjoint_same_country_donor"], 0)
        primary_targets = {r["target"] for r in primary["cohort"]}
        for row in secondary["cohort"]:
            self.assertIn(row["target"], primary_targets)
            a = by_code[row["target"]]
            for k in ("c_s", "b_s", "b2_s"):
                self.assertTrue(f.subject_disjoint(a, by_code[row[k]]))
            self.assertEqual(by_code[row["c_s"]]["country_code"], a["country_code"])
            self.assertNotEqual(row["b_s_country"], row["b2_s_country"])

    def test_development_cohort_keeps_every_primary_target(self):
        regions = list(self.regions)
        for j in range(6):
            regions.append(region(f"P.{j:02d}", "P", [777, 9000 + j], 999))
        eligible = {r["code"] for r in regions}
        out = f.development_cohort(regions, eligible)
        uncapped = f.assign(regions, eligible, target_cap=None, require_b2=True)
        self.assertEqual(out["primary"]["cohort"], uncapped["cohort"])
        self.assertEqual(set(out["subject_arms"]), {r["target"] for r in uncapped["cohort"]})
        self.assertTrue(any(not v for v in out["subject_arms"].values()))

    def test_development_regions_load(self):
        regions = f.development_regions()
        self.assertEqual(len(regions), len({r["code"] for r in regions}))
        self.assertGreater(len(regions), 1500)
        for r in regions[:50]:
            self.assertEqual(r["length"], len(r["token_ids"]))
            self.assertEqual(r["token_ids"][:4], HEAD)

    def test_envelope_exact_comparison(self):
        cohort = [{"target_country": "A", "b_country": "B", "b2_country": "C"},
                  {"target_country": "A", "b_country": "C", "b2_country": "D"},
                  {"target_country": "E", "b_country": "B", "b2_country": "D"},
                  {"target_country": "F", "b_country": "C", "b2_country": "B"}]
        got = f.concentration(cohort)
        self.assertEqual(got["target"], [2, 4])
        self.assertEqual(got["donor"], [3, 4])            # C in rows 1, 2, 4
        self.assertTrue(f.envelope_check(cohort, {"target": [1, 2], "donor": [3, 4]})["pass"])
        out = f.envelope_check(cohort, {"target": [49, 100], "donor": [3, 4]})
        self.assertFalse(out["pass"])
        self.assertFalse(out["within"]["target"])

    def test_load_envelope_binds_to_the_calibration_hash(self):
        import hashlib
        path = Path(__file__).resolve().parent.parent / "bench/gw-breadcrumb-2/calibration.modelfree.json"
        if not path.exists():
            self.skipTest("calibration output not present")
        sha = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
        env = f.load_envelope(path, sha)
        self.assertEqual(env, {"target": [16, 194], "donor": [14, 139]})
        with self.assertRaises(ValueError):
            f.load_envelope(path, "sha256:" + "0" * 64)

    def test_ineligible_regions_are_never_donors(self):
        eligible = {r["code"] for r in self.regions if not r["code"].endswith(".00")}
        out = f.assign(self.regions, eligible, target_cap=20, require_b2=True)
        for row in out["cohort"]:
            for k in ("target", "b", "b2", "c", "c2"):
                self.assertIn(row[k], eligible)


if __name__ == "__main__":
    unittest.main()
