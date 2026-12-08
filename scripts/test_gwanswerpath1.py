"""GW-ANSWER-PATH-1 rung 1: path rule, protocols, admission and the registered statements."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import gwanswerpath1 as ap

ROOT = Path(__file__).resolve().parents[1]
POOL = ROOT / "bench/gw-answer-path-1/pool.json"
LOCATED, IN, A, CITY = 500, 501, 502, 503
LAYERS = 3


def entity(i, half="held_out", country=None):
    cells = {}
    for family in ap.FAMILIES:
        for word_of in ("seat", "country", "neutral"):
            cell = {"token_ids": [2, {"seat": 5, "country": 6, "neutral": 7}[word_of], 100 + i, 9]}
            if word_of != "neutral":
                cell["accepted"] = [(1000 if word_of == "seat" else 2000) + i]
            cells[f"{word_of}|{family}"] = cell
    return {"code": f"E{i:03d}", "country_code": country or f"C{i % 20:02d}", "half": half,
            "rank": i, "cells": cells}


def pool(n=60):
    entities = [entity(i, "development" if i < n else "held_out") for i in range(2 * n)]
    return {"entities": entities,
            "candidates": {"seat": [1000 + i for i in range(2 * n)],
                           "country": [2000 + i for i in range(2 * n)]}}


class Paths(unittest.TestCase):
    def test_the_path_is_what_precedes_the_first_accepted_token_within_reach(self):
        self.assertEqual(ap.path_of([LOCATED, IN, 77, 5], [77]), (LOCATED, IN))
        self.assertEqual(ap.path_of([77, 5], [77]), ())
        self.assertIsNone(ap.path_of([1, 2, 3, 4, 5, 6, 7, 77], [77]))   # beyond MAX_PATH
        self.assertEqual(ap.path_of([1, 2, 3, 4, 5, 6, 77], [77]), (1, 2, 3, 4, 5, 6))
        self.assertIsNone(ap.path_of([1, 2], [77]))

    def natural(self, body, continuation_of):
        out = {}
        for e in body["entities"]:
            if e["half"] != "development":
                continue
            for relation in ap.RELATIONS:
                for family in ap.FAMILIES:
                    answer = e["cells"][f"{relation}|{family}"]["accepted"][0]
                    out[f"{e['code']}|{relation}|{family}|natural"] = {
                        "continuation": continuation_of(e, relation, family, answer)}
        return out

    def test_the_modal_path_and_its_equal_length_alternative_come_from_development(self):
        body = pool()

        def continuation(e, relation, family, answer):
            if relation == "country" and family == "canonical":
                if e["rank"] < 30:
                    return [LOCATED, IN, answer]
                if e["rank"] < 45:
                    return [A, CITY, answer]
                return [A, answer]
            if relation == "seat" and family == "canonical":
                return [answer] if e["rank"] < 50 else [A, answer]
            return [A, CITY, 1, 2, 3, 4, 5, 6]            # the answer never comes
        paths = ap.fix_paths(body, self.natural(body, continuation))
        country = paths["country|canonical"]
        self.assertEqual(country["modal_path"], [LOCATED, IN])
        self.assertEqual(country["alternative_path"], [A, CITY])
        self.assertEqual((country["modal_count"], country["eligible"]), (30, True))
        self.assertEqual(country["answer_first"], 0)
        seat = paths["seat|canonical"]
        self.assertEqual((seat["answer_first"], seat["modal_path"], seat["eligible"]),
                         (50, [A], False))                # 10 of 60 is under the share floor
        self.assertIsNone(seat["alternative_path"])
        self.assertEqual(paths["seat|question"]["modal_path"], None)
        self.assertFalse(paths["seat|question"]["eligible"])

    def test_held_out_continuations_never_enter_the_path_rule(self):
        body = pool()
        natural = self.natural(body, lambda e, r, f, answer: [LOCATED, answer])
        self.assertEqual(len(natural), 60 * 4)
        self.assertEqual(ap.fix_paths(body, natural)["country|canonical"]["modal_count"], 60)


def write_pool(root, body):
    path = root / "pool.json"
    path.write_text(json.dumps(body))
    return path


class Protocols(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.body = pool(4)
        self.pool_path = write_pool(self.root, self.body)

    def test_discovery_lists_only_development_prompts_with_a_greedy_continuation(self):
        protocol = ap.discovery_protocol(self.pool_path, "/models/x")
        self.assertEqual(len(protocol["rows"]), 4 * 4)
        self.assertTrue(all(r["greedy"] == ap.CONTINUATION for r in protocol["rows"]))
        self.assertTrue(all(r["row_id"].startswith(("E000", "E001", "E002", "E003"))
                            for r in protocol["rows"]))
        self.assertTrue(all(r["read_from"] == len(r["token_ids"]) - 1 for r in protocol["rows"]))

    def test_readout_forces_the_frozen_paths_on_held_out_entities_only(self):
        paths = {"country|canonical": {"eligible": True, "modal_path": [LOCATED, IN],
                                       "alternative_path": [A, CITY]},
                 "seat|canonical": {"eligible": False, "modal_path": [A],
                                    "alternative_path": None}}
        protocol = ap.readout_protocol(self.pool_path, "/models/x", paths)
        rows = {r["row_id"]: r for r in protocol["rows"]}
        self.assertEqual(len(rows), 4 * (1 + 3 * 2) + 4)     # and a natural row where ineligible
        self.assertIn("E004|seat|canonical|natural", rows)
        self.assertNotIn("E004|seat|canonical|query|modal", rows)
        self.assertFalse(any(r.startswith(("E000", "E001", "E002", "E003")) for r in rows))
        query = rows["E004|country|canonical|query|modal"]
        cross = rows["E004|country|canonical|cross|modal"]
        neutral = rows["E004|country|canonical|neutral|alternative"]
        self.assertEqual(query["token_ids"], [2, 6, 104, 9, LOCATED, IN])
        self.assertEqual(cross["token_ids"], [2, 5, 104, 9, LOCATED, IN])
        self.assertEqual(neutral["token_ids"], [2, 7, 104, 9, A, CITY])
        self.assertEqual((query["read_from"], query["greedy"]), (3, 0))
        self.assertEqual(query["own"], {"seat": [1004], "country": [2004]})
        self.assertEqual(rows["E004|country|canonical|natural"]["greedy"], ap.CONTINUATION)

    def test_a_trio_that_differs_beyond_the_relation_word_is_refused(self):
        def trio(**changes):
            rows = {v: {"token_ids": [2, w, 104, 9, LOCATED, IN], "read_from": 3}
                    for v, w in (("query", 6), ("cross", 5), ("neutral", 7))}
            for variant, change in changes.items():
                rows[variant].update(change)
            return rows
        ap.check_alignment(trio(), [LOCATED, IN])
        for changes, pattern in (
                ({"cross": {"token_ids": [2, 5, 105, 9, LOCATED, IN]}}, "more than the relation"),
                ({"neutral": {"token_ids": [2, 6, 104, 9, LOCATED, IN]}}, "more than the relation"),
                ({"cross": {"token_ids": [2, 5, 104, 9, LOCATED]}}, "length"),
                ({"cross": {"read_from": 2}}, "where it is read"),
                ({"query": {"token_ids": [2, 6, 104, 9, A, IN]},
                  "cross": {"token_ids": [2, 5, 104, 9, A, IN]},
                  "neutral": {"token_ids": [2, 7, 104, 9, A, IN]}}, "share its path")):
            with self.subTest(changes=changes):
                with self.assertRaisesRegex(ValueError, pattern):
                    ap.check_alignment(trio(**changes), [LOCATED, IN])

    def test_the_first_complete_attempt_is_the_one_read(self):
        stage = self.root / "stage"
        for name, complete in (("attempt-01", False), ("attempt-02", True), ("attempt-03", True)):
            (stage / name).mkdir(parents=True)
            if complete:
                (stage / name / "manifest.json").write_text("{}")
        chosen, attempts = ap.first_complete(stage)
        self.assertEqual(chosen.name, "attempt-02")
        self.assertEqual(attempts, {"admitted": "attempt-02", "incomplete": ["attempt-01"],
                                    "later_complete_not_read": ["attempt-03"]})
        (stage / "attempt-2").mkdir()
        with self.assertRaisesRegex(ValueError, "attempt-NN"):
            ap.first_complete(stage)
        (stage / "attempt-2").rmdir()
        (stage / "attempt-02" / "manifest.json").unlink()
        (stage / "attempt-03" / "manifest.json").unlink()
        with self.assertRaisesRegex(ValueError, "no complete attempt"):
            ap.first_complete(stage)

    def test_only_a_complete_observation_run_under_the_protocol_is_read(self):
        protocol = ap.discovery_protocol(self.pool_path, "/models/x")
        protocol_path = self.root / "protocol.json"
        protocol_path.write_text(json.dumps(protocol))
        run = self.root / "run"
        run.mkdir()

        def write(rows=None, **changes):
            rows = protocol["rows"] if rows is None else rows
            with open(run / "observations.jsonl", "w") as handle:
                for row in rows:
                    handle.write(json.dumps({"row_id": row["row_id"], "positions": [],
                                             "continuation": [1]}) + "\n")
            manifest = {"schema": ap.MANIFEST_SCHEMA, "status": "complete",
                        "stage": "observation_only", "interventions": 0, "rows": len(rows),
                        "protocol_sha256": ap.file_sha(protocol_path),
                        "pool_sha256": ap.file_sha(self.pool_path),
                        "executable_sha256": "sha256:exe",
                        "lines_sha256": ap.file_sha(run / "observations.jsonl")}
            manifest.update(changes)
            (run / "manifest.json").write_text(json.dumps(manifest))

        def load(rows=None):
            expected = dict(protocol, **({} if rows is None else rows))
            return ap.load_run(protocol_path, run, expected,
                               ap.file_sha(self.pool_path), "sha256:exe")

        write()
        self.assertEqual(len(load()[0]), 16)
        for change in ({"rows": protocol["rows"][1:]}, {"container": "/models/y"},
                       {"candidates": {"seat": [1], "country": [2]}}):
            with self.assertRaisesRegex(ValueError, "not the one this script generates"):
                load(rows=change)
        for changes, pattern in (({"status": "partial"}, "complete observation run"),
                                 ({"interventions": 1}, "observation-only"),
                                 ({"protocol_sha256": "sha256:x"}, "under this protocol"),
                                 ({"pool_sha256": "sha256:x"}, "frozen pool"),
                                 ({"executable_sha256": "sha256:x"}, "frozen executable"),
                                 ({"lines_sha256": "sha256:x"}, "do not match")):
            write(**changes)
            with self.subTest(changes=changes):
                with self.assertRaisesRegex(ValueError, pattern):
                    load()
        write(rows=protocol["rows"][:-1])
        with self.assertRaisesRegex(ValueError, "does not cover"):
            load()
        write(rows=list(reversed(protocol["rows"])))
        with self.assertRaisesRegex(ValueError, "in order"):
            load()


def simulate(body, paths, hit, follows=lambda e: True, answers=lambda e: True, late=()):
    """Runs for the held-out half. `hit(variant, path, position)` -> probability-like 0/1 rule."""
    runs = {}
    for e in body["entities"]:
        if e["half"] != "held_out":
            continue
        for key, entry in paths.items():
            relation, family = key.split("|")
            answer = e["cells"][f"{relation}|{family}"]["accepted"][0]
            modal = entry["modal_path"]
            runs[f"{e['code']}|{key}|natural"] = {
                "continuation": (modal + ([78, answer] if e["rank"] in late else
                                          [answer if answers(e) else 77])) if follows(e)
                else [A, CITY, 1, 2, 3, 4, 5, 6]}
            column = 2 * ap.RELATIONS.index(relation)
            for variant in ("query", "cross", "neutral"):
                for name in ("modal", "alternative"):
                    positions = []
                    for position in range(len(modal) + 1):
                        cell = [9, 0, 9, 0]
                        cell[column] = 1 if hit(e, variant, name, position) else 5
                        positions.append({"position": position,
                                          "vocab_rank": [3, 3],
                                          "layers": [list(cell) for _ in range(LAYERS)]})
                    runs[f"{e['code']}|{key}|{variant}|{name}"] = {"positions": positions}
    return runs


class Statements(unittest.TestCase):
    PATHS = {"country|canonical": {"eligible": True, "modal_path": [LOCATED, IN],
                                   "alternative_path": [A, CITY], "alternative_count": 7}}

    def analyse(self, hit, follows=lambda e: True, n=60, answers=lambda e: True, late=()):
        body = pool(n)
        report = ap.analyze(body, self.PATHS,
                            simulate(body, self.PATHS, hit, follows, answers, late))
        return report["templates"]["country|canonical"]

    def test_an_answer_resolved_before_generation_holds_s1_and_s2_but_not_s3(self):
        result = self.analyse(lambda e, v, p, pos: v == "query")
        s = result["statements"]
        self.assertEqual(result["status"], "analysed")
        self.assertTrue(s["S1_separable_at_emission"]["holds"])
        self.assertTrue(s["S2_before_generation"]["holds"])
        self.assertFalse(s["S3_gained_along_path"]["holds"])
        self.assertEqual(result["by_position_last_layer"]["0"]["contrast"], 1.0)

    def test_an_answer_that_appears_only_at_the_emitting_position_holds_s3_not_s2(self):
        result = self.analyse(lambda e, v, p, pos: v == "query" and pos == 2)
        s = result["statements"]
        self.assertTrue(s["S1_separable_at_emission"]["holds"])
        self.assertFalse(s["S2_before_generation"]["holds"])
        self.assertTrue(s["S3_gained_along_path"]["holds"])
        self.assertEqual(s["S3_gained_along_path"]["contrast"], 1.0)

    def test_an_entity_only_readout_is_not_credited_as_resolving_the_query(self):
        # The answer is selected whatever relation is asked: hits equal crosses.
        result = self.analyse(lambda e, v, p, pos: v in ("query", "cross"))
        self.assertEqual(result["status"], "relation_not_separable_at_emission")
        # Nothing is read past a failed S1: neither held nor not held.
        self.assertIsNone(result["statements"]["S2_before_generation"]["holds"])
        self.assertIsNone(result["statements"]["S3_gained_along_path"]["holds"])
        self.assertEqual(result["by_position_last_layer"]["2"]["hit"], 1.0)
        self.assertEqual(result["by_position_last_layer"]["2"]["contrast"], 0.0)

    def test_path_identity_is_described_and_carries_no_statement(self):
        result = self.analyse(lambda e, v, p, pos: v == "query" and p == "modal" and pos == 2)
        identity = result["descriptive"]["path_identity"]
        self.assertEqual((identity["difference"], identity["hit_under_alternative"]), (1.0, 0.0))
        self.assertNotIn("holds", identity)
        self.assertEqual(set(result["statements"]),
                         {"S1_separable_at_emission", "S2_before_generation",
                          "S3_gained_along_path"})
        same = self.analyse(lambda e, v, p, pos: v == "query" and pos == 2)
        self.assertEqual(same["descriptive"]["path_identity"]["difference"], 0.0)

    def test_the_cohort_is_not_conditioned_on_the_answer_being_given(self):
        # Half the entities take the modal path and then say something else.
        said = lambda e: e["rank"] % 2 == 0
        result = self.analyse(lambda e, v, p, pos: v == "query" and said(e), answers=said)
        self.assertEqual(result["cohort"], 60)
        self.assertEqual(result["natural"], {"begins_with_the_modal_path": 60,
                                             "of_which_then_the_answer": 30,
                                             "answer_first": 0, "neither": 0,
                                             "excluded_answer_token_in_the_modal_path": 0})
        self.assertEqual(result["statements"]["S1_separable_at_emission"]["hit_at_emitting"], 0.5)
        then = result["descriptive"]["natural_run_then_gives_the_answer"]
        self.assertEqual((then["cohort_entities"], then["hit_at_emitting_among_them"],
                          then["hit_at_emitting_among_the_rest"]), (30, 1.0, 0.0))

    def test_an_answer_that_comes_after_more_tokens_is_not_counted_as_following(self):
        # Entities 60..69 continue modal path, another token, then the answer.
        result = self.analyse(lambda e, v, p, pos: v == "query", late=range(60, 70))
        self.assertEqual(result["natural"]["of_which_then_the_answer"], 50)
        self.assertEqual(
            result["descriptive"]["natural_run_then_gives_the_answer"]["cohort_entities"], 50)

    def test_an_entity_whose_answer_token_is_in_the_modal_path_is_excluded_and_counted(self):
        body = pool(60)
        body["entities"][60]["cells"]["country|canonical"]["accepted"] = [IN]
        runs = simulate(body, self.PATHS, lambda e, v, p, pos: v == "query")
        result = ap.analyze(body, self.PATHS, runs)["templates"]["country|canonical"]
        self.assertEqual(result["cohort"], 59)
        self.assertEqual(result["natural"]["excluded_answer_token_in_the_modal_path"], 1)

    def test_sensitivities_are_reported_beside_the_statements(self):
        result = self.analyse(lambda e, v, p, pos: v == "query")
        d = result["descriptive"]
        self.assertEqual(d["largest_country"], {"code": "C00", "share": 3 / 60})
        left = d["leave_largest_country_out"]
        self.assertEqual((left["S2_before_generation"]["lower"],
                          left["S2_before_generation"]["holds"]), (1.0, True))
        self.assertEqual((left["S1_separable_at_emission"]["hit_at_emitting"],
                          left["S1_separable_at_emission"]["holds"]), (1.0, True))
        self.assertEqual(d["hit_minus_neutral"]["P0"]["contrast"], 1.0)
        self.assertEqual(d["answer_token_in_prompt"]["cohort_entities"], 0)
        self.assertEqual(result["by_position_last_layer"]["2"]["answer_is_the_next_token"], 0.0)

    def test_a_partial_effect_has_a_bound_below_its_point(self):
        # Whole countries differ, so the country-clustered bound has real width.
        result = self.analyse(lambda e, v, p, pos: v == "query" and e["rank"] % 20 < 13)
        s2 = result["statements"]["S2_before_generation"]
        self.assertAlmostEqual(s2["contrast"], 13 / 20, places=2)
        self.assertLess(s2["lower"], s2["contrast"])
        self.assertTrue(s2["holds"])

    def test_only_entities_that_follow_the_modal_path_naturally_are_analysed(self):
        result = self.analyse(lambda e, v, p, pos: v == "query", follows=lambda e: e["rank"] % 2 == 0)
        self.assertEqual(result["cohort"], 30)
        self.assertEqual(result["natural"]["neither"], 30)
        self.assertEqual(result["status"], "insufficient_coverage")
        self.assertNotIn("statements", result)

    def test_an_ineligible_template_is_reported_and_not_analysed(self):
        body = pool(4)
        paths = {"seat|canonical": {"eligible": False, "modal_path": [A],
                                    "alternative_path": None}}
        runs = {f"{e['code']}|seat|canonical|natural": {
            "continuation": [e["cells"]["seat|canonical"]["accepted"][0]]}
            for e in body["entities"] if e["half"] == "held_out"}
        result = ap.analyze(body, paths, runs)["templates"]["seat|canonical"]
        self.assertEqual(result["status"], "path_not_eligible")
        self.assertEqual(result["natural"]["answer_first"], 4)
        self.assertNotIn("statements", result)


class Freeze(unittest.TestCase):
    def test_a_changed_file_is_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ap.FROZEN_FILES:
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_text(name)
            index = root / "freeze.json"
            index.write_text(json.dumps(
                {"files": {name: ap.file_sha(root / name) for name in ap.FROZEN_FILES}}))
            self.assertEqual(set(ap.load_freeze(index, root)["files"]), set(ap.FROZEN_FILES))
            (root / "scripts/gwanswerpath1.py").write_text("edited")
            with self.assertRaisesRegex(ValueError, "gwanswerpath1.py"):
                ap.load_freeze(index, root)


@unittest.skipUnless(POOL.exists(), "pool not present")
class FrozenPool(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pool = json.loads(POOL.read_text(encoding="utf-8"))

    def test_it_is_disjoint_from_the_construct_2_population_and_split_in_half_by_rank(self):
        used = {e["code"] for e in json.loads(
            (ROOT / "bench/gw-sg-construct-2/ontology.json").read_text())["capped_region_entities"]}
        entities = self.pool["entities"]
        self.assertFalse(used & {e["code"] for e in entities})
        self.assertEqual([e["rank"] for e in entities], list(range(len(entities))))
        ranked = [e["code"] for e in entities]
        self.assertEqual(ranked, sorted(ranked, key=ap.rank_key))
        half = len(entities) // 2
        self.assertTrue(all(e["half"] == "development" for e in entities[:half]))
        self.assertTrue(all(e["half"] == "held_out" for e in entities[half:]))

    def test_prompts_differ_in_one_word_and_have_equal_length_for_all_three_words(self):
        for e in self.pool["entities"]:
            for family in ap.FAMILIES:
                cells = [e["cells"][f"{w}|{family}"]["token_ids"]
                         for w in ("seat", "country", "neutral")]
                self.assertEqual(len({len(c) for c in cells}), 1, e["region"])
                differing = sum(len({c[i] for c in cells}) > 1 for i in range(len(cells[0])))
                self.assertEqual(differing, 1, e["region"])

    def test_every_own_answer_is_in_its_candidate_set(self):
        for relation in ap.RELATIONS:
            candidates = set(self.pool["candidates"][relation])
            for e in self.pool["entities"]:
                for family in ap.FAMILIES:
                    self.assertTrue(set(e["cells"][f"{relation}|{family}"]["accepted"])
                                    <= candidates)

    def test_the_freeze_check_passes_on_it_and_refuses_a_second_differing_token(self):
        ap.check_pool(self.pool)
        broken = json.loads(json.dumps(self.pool))
        broken["entities"][0]["cells"]["neutral|canonical"]["token_ids"][0] += 1
        with self.assertRaisesRegex(ValueError, "beyond the relation word"):
            ap.check_pool(broken)


if __name__ == "__main__":
    unittest.main()
