"""GW-ANSWER-PREFIX-1: prefix rule, protocol and the registered statements."""
import json
import tempfile
import unittest
from pathlib import Path

import gwanswerpath1 as path1
import gwanswerprefix1 as ap
from test_gwanswerpath1 import pool

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / ap.PROTOCOL
LOCATED, IN, KNOWN, FOR, A = 500, 501, 502, 503, 504
LAYERS = 3
FIXED = {"prefix": [LOCATED, IN], "alternative": [KNOWN, FOR]}


def natural(body, opening_of):
    return {f"{e['code']}|{ap.KEY}|natural": {"continuation": opening_of(e) + [9, 9]}
            for e in body["entities"] if e["half"] == "development"}


class Prefix(unittest.TestCase):
    def test_the_prefix_is_the_commonest_opening_and_the_alternative_the_runner_up(self):
        body = pool()
        fixed = ap.fix_prefix(body, natural(body, lambda e: (
            [LOCATED, IN] if e["rank"] < 30 else [KNOWN, FOR] if e["rank"] < 50 else [A, 7])))
        self.assertEqual((fixed["prefix"], fixed["prefix_count"]), ([LOCATED, IN], 30))
        self.assertEqual((fixed["alternative"], fixed["alternative_count"]), ([KNOWN, FOR], 20))
        self.assertEqual(fixed["openings_seen"], 3)

    def test_a_tie_goes_to_the_smaller_token_ids(self):
        body = pool()
        fixed = ap.fix_prefix(body, natural(body, lambda e: (
            [LOCATED, IN] if e["rank"] < 20 else [KNOWN, FOR] if e["rank"] < 40 else [A, 7])))
        self.assertEqual((fixed["prefix"], fixed["alternative"]), ([LOCATED, IN], [KNOWN, FOR]))

    def test_an_opening_too_rare_or_alone_is_refused(self):
        body = pool()
        with self.assertRaisesRegex(ValueError, "enough development"):
            ap.fix_prefix(body, natural(body, lambda e: [e["rank"], 1]))
        with self.assertRaisesRegex(ValueError, "no alternative"):
            ap.fix_prefix(body, natural(body, lambda e: [LOCATED, IN]))

    def test_held_out_continuations_never_enter_the_rule(self):
        body = pool()
        rows = natural(body, lambda e: [LOCATED, IN] if e["rank"] % 2 else [KNOWN, FOR])
        self.assertEqual(len(rows), 60)
        self.assertEqual(ap.fix_prefix(body, rows)["development_entities"], 60)


class Protocol(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.pool_path = Path(self.temp.name) / "pool.json"
        self.pool_path.write_text(json.dumps(pool(4)))

    def test_every_held_out_region_gets_a_natural_run_and_three_prompts_per_opening(self):
        body = ap.build_protocol(self.pool_path, "/models/x", FIXED)
        rows = {r["row_id"]: r for r in body["rows"]}
        self.assertEqual(len(rows), 4 * 7)
        self.assertFalse(any(r.startswith(("E000", "E001", "E002", "E003")) for r in rows))
        self.assertEqual(rows["E004|query|prefix"]["token_ids"], [2, 6, 104, 9, LOCATED, IN])
        self.assertEqual(rows["E004|cross|prefix"]["token_ids"], [2, 5, 104, 9, LOCATED, IN])
        self.assertEqual(rows["E004|neutral|alternative"]["token_ids"],
                         [2, 7, 104, 9, KNOWN, FOR])
        self.assertEqual((rows["E004|query|prefix"]["read_from"],
                          rows["E004|query|prefix"]["greedy"]), (3, 0))
        self.assertEqual(rows["E004|natural"]["token_ids"], [2, 6, 104, 9])
        self.assertEqual(rows["E004|natural"]["greedy"], path1.CONTINUATION)
        self.assertEqual(body["openings"], FIXED)

    def test_an_opening_that_contains_a_candidate_answer_is_refused(self):
        with self.assertRaisesRegex(ValueError, "candidate answer"):
            ap.build_protocol(self.pool_path, "/models/x",
                              {"prefix": [LOCATED, 2004], "alternative": [KNOWN, FOR]})


def simulate(body, hit, begins=lambda e: True, seat=lambda e, v, a, p: False):
    """Runs for the held-out half. `hit(e, variant, arm, position)` -> the country is rank 1."""
    runs = {}
    for e in body["entities"]:
        if e["half"] != "held_out":
            continue
        runs[f"{e['code']}|natural"] = {
            "continuation": (FIXED["prefix"] if begins(e) else FIXED["alternative"]) + [9]}
        for variant in ap.VARIANTS:
            for arm in ap.ARMS:
                positions = []
                for position in range(3):
                    cell = [1 if seat(e, variant, arm, position) else 5, 0,
                            1 if hit(e, variant, arm, position) else 5, 0]
                    positions.append({"position": position, "vocab_rank": [3, 1],
                                      "layers": [list(cell) for _ in range(LAYERS)]})
                runs[f"{e['code']}|{variant}|{arm}"] = {"positions": positions,
                                                         "forced": FIXED[arm]}
    return runs


class Statements(unittest.TestCase):
    def analyse(self, hit, **kw):
        body = pool(60)
        return ap.analyze(body, simulate(body, hit, **kw))

    def holds(self, report):
        return {name[:2]: entry["holds"] for name, entry in report["statements"].items()}

    def test_the_cohort_is_every_held_out_region_whatever_it_continues_with(self):
        report = self.analyse(lambda e, v, a, p: True, begins=lambda e: e["rank"] % 3 == 0)
        self.assertEqual((report["cohort"], report["countries"]), (60, 20))
        d = report["descriptive"]
        self.assertEqual((d["natural_run_begins_with_the_prefix"]["entities"],
                          d["natural_run_does_not"]["entities"]), (20, 40))

    def test_a_reading_that_ignores_the_relation_word_holds_s1_and_not_s2_or_s3(self):
        # The country is read after the prefix under every prompt word.
        report = self.analyse(lambda e, v, a, p: a == "prefix" and p == 2)
        self.assertEqual(self.holds(report), {"S1": True, "S2": False, "S3": False,
                                              "S4": True, "S5": True})
        self.assertIn("S5_higher_under_the_prefix_than_the_alternative", report["statements"])
        self.assertEqual(report["descriptive"]["by_position_last_layer"]["prefix|2"]["cross"], 1.0)

    def test_a_relation_conditioned_reading_present_from_the_prompt_holds_s2_and_s3_not_s4(self):
        report = self.analyse(lambda e, v, a, p: v == "query")
        self.assertEqual(self.holds(report), {"S1": True, "S2": True, "S3": True,
                                              "S4": False, "S5": False})

    def test_a_reading_that_names_one_country_for_everyone_is_not_entity_evidence(self):
        # Rank 1 only for the commonest country's regions: a constant answer.
        report = self.analyse(lambda e, v, a, p: e["country_code"] == "C00")
        s1 = report["statements"]["S1_entity_evidence_after_the_prefix"]
        self.assertEqual((s1["contrast"], s1["holds"]), (0.0, False))

    def test_s1_needs_the_hit_floor_as_well_as_the_bound(self):
        # 40% of regions, spread across countries: above the constant by more than delta.
        report = self.analyse(lambda e, v, a, p: (e["rank"] // 20 + e["rank"] % 20) % 5 in (1, 2))
        s1 = report["statements"]["S1_entity_evidence_after_the_prefix"]
        self.assertGreater(s1["lower"], ap.DELTA)
        self.assertEqual((s1["hit"], s1["holds"]), (0.4, False))

    def test_a_partial_effect_has_a_bound_below_its_point(self):
        report = self.analyse(lambda e, v, a, p: v == "query" and e["rank"] % 20 < 13)
        s2 = report["statements"]["S2_relation_evidence_before_generation"]
        self.assertAlmostEqual(s2["contrast"], 13 / 20, places=2)
        self.assertLess(s2["lower"], s2["contrast"])

    def test_descriptive_readings_are_reported_beside_the_statements(self):
        report = self.analyse(lambda e, v, a, p: v == "query" and p >= 1,
                              seat=lambda e, v, a, p: v == "cross")
        d = report["descriptive"]
        self.assertEqual(d["steps"]["after_first_token_minus_P0"]["contrast"], 1.0)
        self.assertEqual(d["steps"]["after_second_minus_first"]["contrast"], 0.0)
        cell = d["by_position_last_layer"]["prefix|2"]
        self.assertEqual((cell["seat_hit_under_seat_word"], cell["seat_hit_under_country_word"],
                          cell["country_is_the_next_token"]), (1.0, 0.0, 1.0))
        self.assertEqual(len(d["by_layer"]["0"]["hit"]), LAYERS)
        self.assertEqual(report["largest_country"], {"code": "C00", "share": 3 / 60})
        left = d["leave_largest_country_out"]["S3_relation_evidence_after_the_prefix"]
        self.assertEqual((left["contrast"], left["holds"]), (1.0, True))
        self.assertEqual(d["steps"]["cross_after_prefix_minus_P0"]["contrast"], 0.0)
        self.assertEqual(cell["top_country_tokens"], [(0, 60)])

    def test_leaving_the_largest_country_out_keeps_a_constant_baseline(self):
        # Everyone reads rank 1: 1 - 3/60 with all in, 1 - 3/57 with C00 left out.
        report = self.analyse(lambda e, v, a, p: True)
        name = "S1_entity_evidence_after_the_prefix"
        self.assertAlmostEqual(report["statements"][name]["contrast"], 1 - 3 / 60)
        self.assertAlmostEqual(
            report["descriptive"]["leave_largest_country_out"][name]["contrast"], 1 - 3 / 57)

    def test_forced_openings_are_taken_from_the_protocol_rows(self):
        rows = [{"row_id": "a|natural", "token_ids": [1, 2], "read_from": 1},
                {"row_id": "a|query|prefix", "token_ids": [1, 2, LOCATED, IN], "read_from": 1}]
        runs = {"a|natural": {}, "a|query|prefix": {}}
        ap.attach_forced({"rows": rows}, runs)
        self.assertEqual((runs["a|natural"]["forced"], runs["a|query|prefix"]["forced"]),
                         ([], [LOCATED, IN]))


class Freeze(unittest.TestCase):
    def test_a_changed_file_is_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ap.FROZEN_FILES:
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_text(name)
            index = root / "freeze.json"
            index.write_text(json.dumps(
                {"files": {name: path1.file_sha(root / name) for name in ap.FROZEN_FILES}}))
            self.assertEqual(set(ap.load_freeze(index, root)["files"]), set(ap.FROZEN_FILES))
            (root / ap.PROTOCOL).write_text("edited")
            with self.assertRaisesRegex(ValueError, "protocol.json"):
                ap.load_freeze(index, root)


@unittest.skipUnless(PROTOCOL.exists(), "protocol not present")
class FrozenProtocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.body = json.loads(PROTOCOL.read_text(encoding="utf-8"))
        cls.pool = json.loads((ROOT / ap.POOL).read_text(encoding="utf-8"))

    def test_it_covers_every_held_out_region_and_no_development_region(self):
        held = {e["code"] for e in self.pool["entities"] if e["half"] == "held_out"}
        codes = collections_of(self.body["rows"])
        self.assertEqual(set(codes), held)
        self.assertTrue(all(count == 7 for count in codes.values()))

    def test_it_is_what_the_script_builds_from_the_pool_and_its_recorded_openings(self):
        again = ap.build_protocol(ROOT / ap.POOL, self.body["container"], self.body["openings"])
        self.assertEqual(again["rows"], self.body["rows"])
        self.assertEqual(again["candidates"], self.pool["candidates"])

    def test_every_forced_row_reads_three_positions_and_the_openings_have_equal_length(self):
        openings = self.body["openings"]
        self.assertEqual(len(openings["prefix"]), len(openings["alternative"]))
        for row in self.body["rows"]:
            if row["greedy"] == 0:
                self.assertEqual(len(row["token_ids"]) - row["read_from"], 3)


def collections_of(rows):
    import collections
    return collections.Counter(r["row_id"].split("|")[0] for r in rows)


if __name__ == "__main__":
    unittest.main()
