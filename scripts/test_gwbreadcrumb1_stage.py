"""GW-BREADCRUMB-1: populations, protocol builders, cohort and seal."""
import collections
import json
import tempfile
import unittest
from pathlib import Path

import gwbreadcrumb1 as design
import gwbreadcrumb1_stage as stage

LOCATED, IN = design.PREFIX


class Populations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.regions = stage.load_regions()

    def test_the_strata_are_the_registered_sizes_and_disjoint(self):
        strata = collections.Counter(r["stratum"] for r in self.regions)
        self.assertEqual(strata, {"fresh": 361, "exposed": 795, "pool": 432})
        self.assertEqual(len({r["code"] for r in self.regions}), 1588)
        self.assertEqual(len({r["country"] for r in self.regions if r["stratum"] == "fresh"}),
                         159)

    def test_a_region_with_any_prompt_in_a_shard_that_ran_is_exposed(self):
        by_code = {r["code"]: r for r in self.regions}
        self.assertEqual(by_code["GH.08"]["stratum"], "exposed")

    def test_a_countrys_tokens_are_shared_by_all_its_regions(self):
        by_country = collections.defaultdict(set)
        for r in self.regions:
            by_country[r["country"]].add(tuple(r["tokens"]))
            self.assertTrue(set(r["accepted"]) <= set(r["tokens"]))
            self.assertEqual(r["length"], len(r["token_ids"]))
        self.assertTrue(all(len(v) == 1 for v in by_country.values()))
        self.assertEqual(len(stage.candidate_tokens(self.regions)), 190)

    def test_the_stage_b_protocol_runs_every_region_and_names_no_target(self):
        body = stage.protocol("stage_b", "/models/x", self.regions, self.regions)
        self.assertEqual((len(body["regions"]), body["targets"]), (1588, []))
        self.assertEqual(body["address"], {"site": "ffn", "layers": [26, 23, 20]})
        self.assertEqual((body["prefix_token_ids"], body["continuation_tokens"],
                          body["free_tokens_after_prefix"]), ([LOCATED, IN], 14, 12))

    def test_qualification_touches_pool_regions_only(self):
        chosen = stage.qualification_regions(self.regions)
        self.assertEqual(len(chosen), stage.QUALIFICATION_REGIONS)
        self.assertEqual({r["stratum"] for r in chosen}, {"pool"})

    def test_the_generic_vocabulary_comes_from_pool_paths_and_holds_no_country_token(self):
        vocabulary = stage.generic_vocabulary(self.regions)
        self.assertTrue(vocabulary["token_ids"])
        self.assertFalse(set(vocabulary["token_ids"]) & set(stage.candidate_tokens(self.regions)))


def region(code, country, stratum="fresh", length=4):
    token = 900 + sum(map(ord, country)) % 50
    return {"code": code, "country": country, "region": code, "stratum": stratum,
            "token_ids": [2, 6, 100, 9][:length] + [9] * (length - 4), "length": length,
            "accepted": [token], "tokens": [token]}


def baseline_row(r, continuation):
    return {"code": r["code"], "continuation": continuation,
            "logit_sha256": ["x"] * len(continuation),
            "carrier_sha256": {f"{layer}|{site}": f"sha256:{r['code']}-{layer}-{site}"
                               for layer in (26, 23, 20) for site in ("is", "in")}}


def small_world(countries=45, per_country=3):
    regions = []
    for c in range(countries):
        regions += [region(f"T{c:02d}.{i}", f"T{c:02d}") for i in range(per_country)]
    for c in range(35):
        regions += [region(f"D{c:02d}.0", f"D{c:02d}", stratum="exposed")]
    for r in regions:                                  # one distinct token per country
        r["accepted"] = r["tokens"] = [5000 + sorted({x["country"] for x in regions}).index(
            r["country"])]
    return regions


class Cohort(unittest.TestCase):
    def test_each_ineligibility_reason_is_named(self):
        own, candidates = {900}, {900, 901}
        cases = {"eligible": [LOCATED, IN, 5, 900],
                 "does_not_begin_with_the_prefix": [7, IN, 5, 900],
                 "no_country_within_the_horizon": [LOCATED, IN] + [5] * 12,
                 "another_country_first": [LOCATED, IN, 5, 901, 900],
                 "country_is_the_immediate_token": [LOCATED, IN, 900]}
        for reason, continuation in cases.items():
            self.assertEqual(stage.ineligibility(continuation, own, candidates), reason)

    def baseline(self, regions, eligible=lambda r: True):
        return [baseline_row(r, [LOCATED, IN, 5, 6, r["tokens"][0]] + [1] * 9
                             if eligible(r) else [7, 7] + [1] * 12) for r in regions]

    def test_eligibility_comes_from_the_baseline_and_donors_from_the_frozen_rule(self):
        regions = small_world()
        out = stage.cohort(regions, self.baseline(regions))
        self.assertTrue(out["feasible"])
        self.assertEqual(out["counts"]["targets"], 135)
        self.assertTrue(all(row["k"] == 2 for row in out["cohort"]))
        self.assertEqual(out["baseline_eligibility"]["fresh"], {"eligible": 135})
        plain = [{k: r[k] for k in ("code", "country", "length", "stratum", "tokens")}
                 for r in regions]
        again = design.assign(plain, {r["code"] for r in regions})
        self.assertEqual([(r["target"], r["b"], r["c"]) for r in out["cohort"]],
                         [(r["target"], r["b"], r["c"]) for r in again["cohort"]])

    def test_ineligible_fresh_regions_are_counted_by_the_rule_they_failed(self):
        regions = small_world()
        out = stage.cohort(regions, self.baseline(
            regions, eligible=lambda r: not r["code"].endswith(".2")))
        self.assertEqual(out["baseline_eligibility"]["fresh"],
                         {"does_not_begin_with_the_prefix": 45, "eligible": 90})
        self.assertFalse(any(row["target"].endswith(".2") for row in out["cohort"]))

    def test_a_baseline_that_misses_a_region_is_refused(self):
        regions = small_world()
        with self.assertRaisesRegex(ValueError, "does not cover"):
            stage.cohort(regions, self.baseline(regions)[1:])

    def test_the_seal_binds_cohort_donor_carriers_and_identity_and_refuses_infeasible(self):
        regions = small_world()
        baseline = self.baseline(regions)
        assigned = stage.cohort(regions, baseline)
        body = stage.protocol("stage_b", "/models/x", regions, regions)
        identity = {"executable_sha256": "sha256:exe", "plan_sha256": "sha256:plan"}
        sealed = stage.seal(body, assigned, regions, baseline, identity)
        self.assertEqual((sealed["status"], sealed["executable_sha256"]), ("sealed", "sha256:exe"))
        self.assertEqual(len(sealed["targets"]), 135)
        first = sealed["targets"][0]
        self.assertEqual(first["path"], [LOCATED, IN, 5, 6, first["target_tokens"][0]])
        self.assertFalse(set(first["target_tokens"]) & set(first["donor_tokens"]))
        self.assertEqual(first["donor_carrier_sha256"]["b"]["26|in"],
                         f"sha256:{first['b']}-26-in")
        involved = {t[key] for t in sealed["targets"] for key in ("code", "b", "c")}
        self.assertEqual({r["code"] for r in sealed["regions"]}, involved)
        self.assertEqual(sealed["cohort_counts"], assigned["counts"])
        few = [r for r in regions if r["country"] < "T10" or r["stratum"] == "exposed"]
        small = stage.cohort(few, self.baseline(few))
        self.assertFalse(small["feasible"])
        with self.assertRaisesRegex(ValueError, "infeasible"):
            stage.seal(body, small, few, self.baseline(few), identity)


class Admission(unittest.TestCase):
    def test_only_a_complete_run_of_the_stage_under_the_protocol_is_read(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            regions = small_world(countries=2)
            body = stage.protocol("stage_b", "/models/x", regions, regions)
            protocol_path = root / "protocol.json"
            protocol_path.write_text(json.dumps(body))
            run = root / "run"
            run.mkdir()

            def write(rows, **changes):
                with open(run / "natural.jsonl", "w") as handle:
                    for row in rows:
                        handle.write(json.dumps(row) + "\n")
                manifest = {"schema": stage.MANIFEST_SCHEMA, "status": "complete",
                            "stage": "baseline", "executable_sha256": "sha256:exe",
                            "protocol_sha256": stage.file_sha(protocol_path),
                            "lines_sha256": {"natural.jsonl": stage.file_sha(
                                run / "natural.jsonl")}}
                manifest.update(changes)
                (run / "manifest.json").write_text(json.dumps(manifest))

            rows = [baseline_row(r, [1] * 14) for r in regions]
            load = lambda: stage.load_stage(protocol_path, run, "baseline", "sha256:exe")
            write(rows)
            self.assertEqual(len(load()), len(regions))
            for changes, pattern in (({"status": "partial"}, "complete run"),
                                     ({"stage": "qualify"}, "not a baseline run"),
                                     ({"protocol_sha256": "sha256:x"}, "under this protocol"),
                                     ({"executable_sha256": "sha256:x"}, "frozen executable"),
                                     ({"lines_sha256": {}}, "do not match")):
                write(rows, **changes)
                with self.subTest(changes=changes):
                    with self.assertRaisesRegex(ValueError, pattern):
                        load()
            write(rows[:-1])
            with self.assertRaisesRegex(ValueError, "in order"):
                load()


if __name__ == "__main__":
    unittest.main()
