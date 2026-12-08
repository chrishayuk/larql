"""GW-BREADCRUMB-1: admission of the transplant run and the report."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import gwbreadcrumb1 as design
import gwbreadcrumb1_report as report
import gwbreadcrumb1_stage as stage

LOCATED, IN = design.PREFIX
CANDIDATES = list(range(900, 990))
GENERIC = {5, 6}


def sealed(n=120):
    targets = []
    for i in range(n):
        country, b_country = i % 40, 40 + (i * 7) % 30
        targets.append({
            "code": f"A{i:03d}", "b": f"B{i:03d}", "c": f"C{i:03d}", "k": 2,
            "country": f"T{country}", "b_country": f"D{b_country}",
            "b_stratum": "exposed" if i % 2 else "pool", "c_stratum": "fresh",
            "target_tokens": [900 + country], "donor_tokens": [900 + b_country],
            "path": [LOCATED, IN, 5, 6 if i % 4 else 77, 900 + country],
            "donor_carrier_sha256": {role: {f"{layer}|{site}": f"{role}{i}-{layer}-{site}"
                                            for layer in (26, 23, 20) for site in ("is", "in")}
                                     for role in ("b", "c")}})
    return {"status": "sealed", "address": {"site": "ffn", "layers": [26, 23, 20]},
            "candidate_token_ids": CANDIDATES, "targets": targets,
            "prefix_token_ids": [LOCATED, IN], "continuation_tokens": 14,
            "free_tokens_after_prefix": 12,
            "regions": [{"code": t[key]} for t in targets for key in ("code", "b", "c")],
            "executable_sha256": "sha256:exe", "plan_sha256": "sha256:plan"}


def outcome_rows(body, next_token):
    """`next_token(target, layer, arm)` -> the token named at the answer position."""
    rows = []
    for index, target in enumerate(body["targets"]):
        layers = {}
        for layer in (26, 23, 20):
            arms = {}
            for arm, role in (("T-in", "b"), ("K-in", "c"), ("T-0", "b"), ("K-0", "c")):
                token = next_token(target, layer, arm)
                logits = [1.0 if c == token else 0.0 for c in CANDIDATES]
                site = "in" if arm.endswith("in") else "is"
                carried = target["donor_tokens"] if role == "b" else target["target_tokens"]
                arms[arm] = {
                    "donor": target[role],
                    "donor_carrier_sha256": target["donor_carrier_sha256"][role][f"{layer}|{site}"],
                    "donor_readout": [1.0 if c in carried else 0.0 for c in CANDIDATES],
                    "forced_tokens": 4, "next": token, "next_logit_sha256": "x",
                    "candidate_logits": logits,
                    "free": ([token, 5, 6] + [1] * 11)[:12 if site == "in" else 14],
                    "free_logit_sha256": []}
            layers[str(layer)] = arms
        rows.append({"code": target["code"], "k": 2, "identities": 6, "layers": layers})
    return rows


def redirect_at_26(target, layer, arm):
    """The donor's country under T-in at layer 26 only; the target's otherwise."""
    if arm == "T-in" and layer == 26:
        return target["donor_tokens"][0]
    return target["target_tokens"][0]


class Report(unittest.TestCase):
    def test_statements_are_read_at_26_and_23_and_only_described_at_20(self):
        body = sealed()
        out = report.report(body, outcome_rows(body, redirect_at_26), GENERIC)
        primary = out["layers"]["26"]
        self.assertEqual(primary["role"], "primary")
        self.assertEqual({k: v["holds"] for k, v in primary["statements"].items()},
                         {"G1-in": True, "G1-0": True, "S-in": True, "S-0": False,
                          "P": True, "P'": False})
        secondary = out["layers"]["23"]
        self.assertEqual(secondary["role"], "secondary")
        self.assertIs(secondary["statements"]["S-in"]["holds"], False)
        descriptive = out["layers"]["20"]
        self.assertNotIn("statements", descriptive)
        self.assertEqual(descriptive["contrasts"]["S-in"], 0.0)
        self.assertEqual((out["targets"], out["target_countries"], out["b_countries"]),
                         (120, 40, 30))

    def test_the_four_outcomes_and_the_losses_are_reported_for_every_arm(self):
        body = sealed()

        def mixed(target, layer, arm):
            i = int(target["code"][1:])
            if arm == "T-in":
                return [target["donor_tokens"][0], target["target_tokens"][0], 989, 7][i % 4]
            return target["target_tokens"][0]
        d = report.report(body, outcome_rows(body, mixed), GENERIC)["layers"]["26"]["description"]
        self.assertEqual({k: d["arms"]["T-in"][k] for k in design.OUTCOMES},
                         {"target": 0.25, "donor": 0.25, "other_country": 0.25, "none": 0.25})
        self.assertEqual(d["arms"]["T-in"]["target_loss"], 0.75)
        self.assertEqual(d["arms"]["K-in"]["target_loss"], 0.0)
        self.assertEqual(d["country_specific_loss_in"], 0.75)
        self.assertEqual(d["non_redirecting_damage_in"], 0.5)
        self.assertEqual(d["free_continuation"]["T-in"]["donor"], 0.25)
        # The first free token is the replaced position's own output under " in".
        self.assertEqual(d["free_continuation_after_its_first_token"]["T-in"]["none"], 1.0)
        self.assertEqual(d["arms"]["N"], {"target": 1.0, "donor": 0.0, "other_country": 0.0,
                                          "none": 0.0})
        self.assertEqual(d["arms"]["I-in"], d["arms"]["N"])
        self.assertEqual(d["arms"]["T-in"]["median_donor_readout_rank"], 1.0)
        self.assertEqual(d["arms"]["T-in"]["donor_readout_rank_1"], 1.0)
        self.assertEqual(d["arms"]["K-0"]["target_rank_1"], 1.0)

    def test_diagnostic_bounds_never_change_a_statement(self):
        body = sealed()
        entry = report.report(body, outcome_rows(body, redirect_at_26), GENERIC)["layers"]["26"]
        s_in = entry["statements"]["S-in"]
        self.assertEqual(set(s_in["diagnostic_bounds"]),
                         {"by_target_country", "by_donor_country", "pigeonhole"})
        plain = design.decide(report.scored(body, outcome_rows(body, redirect_at_26), 26))
        self.assertEqual({k: v["holds"] for k, v in entry["statements"].items()},
                         {k: v["holds"] for k, v in plain.items()})
        self.assertIs(s_in["fragile"], False)

    def test_sensitivities_are_reported_on_subsets(self):
        body = sealed()
        s = report.report(body, outcome_rows(body, redirect_at_26), GENERIC)["layers"]["26"][
            "sensitivity"]
        self.assertEqual(s["largest_b_country"]["share_of_rows"], 4 / 120)
        self.assertEqual(s["without_the_largest_b_country"]["targets"], 116)
        self.assertEqual(set(s["by_donor_stratum"]), {"exposed", "pool"})
        # One path in four names something outside the generic vocabulary.
        self.assertEqual(s["generic_path_only"]["targets"], 90)
        self.assertTrue(s["generic_path_only"]["statements"]["S-in"]["holds"])

    def test_a_failed_gate_passes_through_the_report_unread_and_never_fragile(self):
        body = sealed()

        def destroyed(target, layer, arm):
            if arm == "T-in":
                return target["donor_tokens"][0]
            return 7 if arm == "K-in" else target["target_tokens"][0]
        entry = report.report(body, outcome_rows(body, destroyed), GENERIC)["layers"]["26"]
        s_in = entry["statements"]["S-in"]
        self.assertFalse(entry["statements"]["G1-in"]["holds"])
        self.assertGreater(s_in["lower"], design.DELTA)
        self.assertIsNone(s_in["holds"])
        self.assertIs(s_in["fragile"], False)
        self.assertEqual(entry["description"]["arms"]["K-in"]["none"], 1.0)

    def test_k_naming_the_donors_country_is_subtracted(self):
        body = sealed()
        both = lambda target, layer, arm: (target["donor_tokens"][0] if arm.endswith("in")
                                           else target["target_tokens"][0])
        entry = report.report(body, outcome_rows(body, both), GENERIC)["layers"]["26"]
        self.assertEqual(entry["statements"]["S-in"]["contrast"], 0.0)
        self.assertFalse(entry["statements"]["G1-in"]["holds"])

    def test_per_target_records_are_kept_and_a_subset_too_small_has_no_statements(self):
        body = sealed()
        out = report.report(body, outcome_rows(body, redirect_at_26), GENERIC)
        records = out["layers"]["26"]["records"]
        self.assertEqual(len(records), 120)
        self.assertEqual((records[0]["T-in"], records[0]["K-in"], records[0]["N"]),
                         ("donor", "target", "target"))
        self.assertIn("T-in|donor_readout_rank", records[0])
        scored = report.scored(body, outcome_rows(body, redirect_at_26), 26)
        self.assertEqual(report.subset(scored, lambda r: r["code"] == "A000"),
                         {"targets": 1, "statements": None})

    def test_a_sealed_target_whose_baseline_does_not_name_its_country_is_refused(self):
        body = sealed()
        body["targets"][3]["path"][-1] = 7
        with self.assertRaisesRegex(ValueError, "does not name its country"):
            report.report(body, outcome_rows(body, redirect_at_26), GENERIC)

    def test_ranks_are_among_the_candidates(self):
        self.assertEqual(report.rank_among([0.1, 0.9, 0.5], [900, 901, 902], {902}), 2)
        self.assertEqual(report.rank_among([0.1, 0.9, 0.9], [900, 901, 902], {902}), 1)


class Admission(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.body = sealed(6)
        self.sealed_path = self.root / "sealed.json"
        self.sealed_path.write_text(json.dumps(self.body))
        self.run = self.root / "run"
        self.run.mkdir()

    def write(self, rows, **changes):
        (self.run / "natural.jsonl").write_text("{}\n")
        with open(self.run / "outcomes.jsonl", "w") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")
        manifest = {"schema": stage.MANIFEST_SCHEMA, "status": "complete", "stage": "transplant",
                    "protocol_sha256": stage.file_sha(self.sealed_path),
                    "executable_sha256": "sha256:exe", "plan_sha256": "sha256:plan",
                    "targets": 6, "regions": 18, "layers": [26, 23, 20],
                    "lines_sha256": {n: stage.file_sha(self.run / n)
                                     for n in ("natural.jsonl", "outcomes.jsonl")}}
        manifest.update(changes)
        (self.run / "manifest.json").write_text(json.dumps(manifest))

    def test_only_a_complete_transplant_run_under_the_seal_is_read(self):
        rows = outcome_rows(self.body, redirect_at_26)
        self.write(rows)
        self.assertEqual(len(report.admit(self.sealed_path, self.run)), 6)
        for changes, pattern in (({"status": "partial"}, "complete run"),
                                 ({"stage": "baseline"}, "not a transplant"),
                                 ({"protocol_sha256": "sha256:x"}, "under this seal"),
                                 ({"executable_sha256": "sha256:x"}, "not the sealed one"),
                                 ({"plan_sha256": "sha256:x"}, "not the sealed one"),
                                 ({"targets": 5}, "counts are not the seal"),
                                 ({"layers": [26, 23]}, "counts are not the seal"),
                                 ({"lines_sha256": {}}, "do not match")):
            self.write(rows, **changes)
            with self.subTest(changes=changes):
                with self.assertRaisesRegex(ValueError, pattern):
                    report.admit(self.sealed_path, self.run)

    def test_missing_rows_arms_identities_or_unsealed_carriers_are_refused(self):
        rows = outcome_rows(self.body, redirect_at_26)
        self.write(rows[:-1])
        with self.assertRaisesRegex(ValueError, "in order"):
            report.admit(self.sealed_path, self.run)
        for damage, pattern in (
                (lambda r: r[0]["layers"]["26"].pop("K-0"), "incomplete"),
                (lambda r: r[0].update(identities=5), "incomplete"),
                (lambda r: r[0]["layers"].pop("20"), "incomplete"),
                (lambda r: r[0]["layers"]["23"]["T-in"].update(donor="B999"), "unsealed carrier"),
                (lambda r: r[0]["layers"]["26"]["K-in"].update(donor_carrier_sha256="x"),
                 "unsealed carrier"),
                (lambda r: r.reverse(), "in order"),
                (lambda r: r[0].update(k=3), "incomplete"),
                (lambda r: r[0]["layers"]["26"]["T-in"].update(forced_tokens=5), "malformed"),
                (lambda r: r[0]["layers"]["26"]["T-0"]["free"].pop(), "malformed"),
                (lambda r: r[0]["layers"]["26"]["T-in"]["candidate_logits"].pop(), "malformed"),
                (lambda r: r[0]["layers"]["23"]["K-0"]["donor_readout"].pop(), "malformed")):
            broken = json.loads(json.dumps(rows))
            damage(broken)
            self.write(broken)
            with self.subTest(pattern=pattern):
                with self.assertRaisesRegex(ValueError, pattern):
                    report.admit(self.sealed_path, self.run)

    def test_a_malformed_sealed_path_is_refused(self):
        self.body["targets"][0]["path"] = self.body["targets"][0]["path"][:-1]
        self.sealed_path.write_text(json.dumps(self.body))
        self.write(outcome_rows(self.body, redirect_at_26))
        with self.assertRaisesRegex(ValueError, "sealed path is malformed"):
            report.admit(self.sealed_path, self.run)

    def bind(self):
        """A root holding a freeze, a baseline and a document the seal names."""
        (self.root / stage.BENCH).mkdir(parents=True)
        (self.root / "rule.py").write_text("rule")
        (self.root / "doc.md").write_text("doc")
        codes = [r["code"] for r in self.body["regions"]]
        carrier = lambda code: {f"{layer}|{site}": f"{code}-{layer}-{site}"
                                for layer in (26, 23, 20) for site in ("is", "in")}
        rows = [{"code": code, "carrier_sha256": carrier(code)} for code in codes]
        (self.root / "baseline.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        for target in self.body["targets"]:
            target["donor_carrier_sha256"] = {role: carrier(target[role]) for role in "bc"}
        freeze = self.root / stage.BENCH / "stage-b-freeze.json"
        freeze.write_text(json.dumps({"files": {"rule.py": stage.file_sha(self.root / "rule.py")},
                                      "executable_sha256": "sha256:exe"}))
        self.body.update({
            "stage_b_freeze_sha256": stage.file_sha(freeze),
            "baseline": {"path": "baseline.jsonl",
                         "sha256": stage.file_sha(self.root / "baseline.jsonl")},
            "document": {"path": "doc.md", "sha256": stage.file_sha(self.root / "doc.md")}})
        return rows

    def test_the_freeze_and_the_seals_own_bindings_are_reverified(self):
        self.bind()
        self.assertEqual(report.verify_bindings(self.body, self.root),
                         self.body["stage_b_freeze_sha256"])
        for path, pattern in (("rule.py", "changed since the stage-B freeze"),
                              ("doc.md", "sealed document changed"),
                              ("baseline.jsonl", "sealed baseline changed")):
            original = (self.root / path).read_text()
            (self.root / path).write_text(original + "x")
            with self.subTest(path=path):
                with self.assertRaisesRegex(ValueError, pattern):
                    report.verify_bindings(self.body, self.root)
            (self.root / path).write_text(original)
        self.body["executable_sha256"] = "sha256:other"
        with self.assertRaisesRegex(ValueError, "another executable"):
            report.verify_bindings(self.body, self.root)
        self.body["stage_b_freeze_sha256"] = "sha256:x"
        with self.assertRaisesRegex(ValueError, "not the one the seal names"):
            report.verify_bindings(self.body, self.root)

    def test_unmodified_rows_and_sealed_carriers_are_checked_against_the_baseline(self):
        rows = self.bind()
        natural = self.run / "natural.jsonl"
        write = lambda items: natural.write_text("".join(json.dumps(r) + "\n" for r in items))
        write(rows)
        self.assertEqual(report.check_natural(self.body, self.run, self.root), 18)
        write(rows[:-1])
        with self.assertRaisesRegex(ValueError, "not the sealed regions"):
            report.check_natural(self.body, self.run, self.root)
        write([dict(rows[0], carrier_sha256={})] + rows[1:])
        with self.assertRaisesRegex(ValueError, "departs from the baseline"):
            report.check_natural(self.body, self.run, self.root)
        write(rows)
        self.body["targets"][0]["donor_carrier_sha256"]["b"] = {}
        with self.assertRaisesRegex(ValueError, "not the baseline's"):
            report.check_natural(self.body, self.run, self.root)

    def test_an_unsealed_protocol_admits_nothing(self):
        self.body["status"] = "stage_b"
        self.sealed_path.write_text(json.dumps(self.body))
        self.write(outcome_rows(self.body, redirect_at_26))
        with self.assertRaisesRegex(ValueError, "not sealed"):
            report.admit(self.sealed_path, self.run)


if __name__ == "__main__":
    unittest.main()
