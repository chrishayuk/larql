"""GW-SG-CONSTRUCT-2 census: frozen population, donor rule, survival and the verdict."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import gwsgconstruct2_census as census

ROOT = Path(__file__).resolve().parents[1]
POPULATION = ROOT / "bench/gw-sg-construct-2/population.json"


def entity(index, country=None, continent="EU", seat_tokens=None, country_tokens=None,
           role="validation", population=200_000):
    country = country or f"C{index:03d}"
    cells = {}
    for family in census.FAMILIES:
        cells[f"seat|{family}"] = {"token_ids": [2, 5, index, 9],
                                   "accepted": seat_tokens or [10_000 + index]}
        cells[f"country|{family}"] = {"token_ids": [2, 6, index, 9],
                                      "accepted": country_tokens or [20_000 + index]}
    return {"code": f"{country}.{index:02d}", "region": f"Region{index}",
            "country_code": country, "country": country, "continent": continent,
            "seat": f"Seat{index}", "seat_aliases": [f"Seat{index}"],
            "seat_population": population, "cells": cells, "rank": index, "role": role}


def natural(entities, wrong=()):
    """First tokens: the accepted token, or a wrong one for the named prompts."""
    first = {}
    for e in entities:
        for key, cell in e["cells"].items():
            name = census.edge(e["code"], *key.split("|"))
            first[name] = 7 if name in wrong else cell["accepted"][0]
    return first


class Donors(unittest.TestCase):
    def test_the_next_in_rank_is_taken_when_it_qualifies(self):
        members = [entity(i) for i in range(4)]
        donors = census.assign_donors(members)
        self.assertEqual(donors, {"C000.00": "C001.01", "C001.01": "C002.02",
                                  "C002.02": "C003.03", "C003.03": "C000.00"})

    def test_a_same_country_or_colliding_neighbour_is_skipped(self):
        members = [entity(0, country="AA"), entity(1, country="AA"),
                   entity(2, seat_tokens=[10_000]), entity(3)]
        donors = census.assign_donors(members)
        # 1 shares a country with 0; 2 shares 0's seat token; 3 is the first clean one.
        self.assertEqual(donors["AA.00"], "C003.03")
        self.assertEqual(donors["AA.01"], "C002.02")

    def test_a_country_token_shared_with_the_donors_seat_is_a_collision(self):
        self.assertTrue(census.collide(entity(0, country_tokens=[5]),
                                       entity(1, seat_tokens=[5])))
        self.assertFalse(census.collide(entity(0), entity(1)))

    def test_an_entity_with_no_possible_donor_has_none(self):
        members = [entity(0, country="AA"), entity(1, country="AA")]
        self.assertEqual(set(census.assign_donors(members).values()), {None})

    def test_the_audit_reports_skips_reuse_and_the_plain_pairing_baseline(self):
        members = [entity(0, country="AA", continent="AS"), entity(1, country="AA"),
                   entity(2), entity(3)]
        donors = census.assign_donors(members)
        audit = census.donor_audit(members, donors)
        self.assertEqual((audit["members"], audit["with_a_donor"]), (4, 4))
        self.assertEqual(audit["took_the_next_in_rank"], 3)
        self.assertEqual(audit["max_skips"], 1)
        self.assertEqual(audit["max_donor_reuse"], 2)   # entity 2 serves 0 and 1
        self.assertAlmostEqual(audit["same_continent_rate"], 0.5)
        self.assertAlmostEqual(audit["same_continent_rate_plain_pairing"], 0.5)


class Verdict(unittest.TestCase):
    def test_the_three_outcomes_and_their_boundaries(self):
        at = lambda v, t, c, s: census.verdict(
            {"validation": v, "test": t, "construction": c, "selection": s, "site": 0})
        self.assertEqual(at(200, 200, 100, 60), "qualifies_at_target")
        self.assertEqual(at(199, 200, 100, 60), "qualifies_at_minimum")
        self.assertEqual(at(150, 150, 75, 45), "qualifies_at_minimum")
        self.assertEqual(at(149, 400, 200, 100), "infeasible")
        self.assertEqual(at(400, 400, 74, 100), "infeasible")
        self.assertEqual(at(400, 400, 200, 44), "infeasible")


class Report(unittest.TestCase):
    def population(self, per_role=6):
        entities, index = [], 0
        for role, _ in census.ROLES:
            for _ in range(per_role):
                entities.append(entity(index, role=role))
                index += 1
        return {"entities": entities}

    def test_an_entity_survives_only_with_all_four_prompts_correct(self):
        population = self.population()
        first_entity = population["entities"][0]
        wrong = {census.edge(first_entity["code"], "country", "question")}
        result = census.report(population, natural(population["entities"], wrong))
        role = result["roles"]["validation"]
        self.assertEqual(role["all_four_prompts_correct"], 5)
        self.assertEqual(role["correct_prompts_per_entity"], {3: 1, 4: 5})
        self.assertNotIn(first_entity["code"], role["donors"])
        self.assertEqual(result["natural_first_token_accuracy"]["country|question"], 29 / 30)
        self.assertEqual(result["natural_first_token_accuracy"]["seat|canonical"], 1.0)

    def test_an_accepted_alias_token_counts_as_correct(self):
        population = self.population()
        target = population["entities"][0]
        for family in census.FAMILIES:
            target["cells"][f"seat|{family}"]["accepted"] = [10_000, 77]
        first = natural(population["entities"])
        first[census.edge(target["code"], "seat", "canonical")] = 77
        result = census.report(population, first)
        self.assertEqual(result["roles"]["validation"]["all_four_prompts_correct"], 6)

    def test_donors_are_drawn_only_from_survivors_of_the_same_role(self):
        population = self.population()
        victim = population["entities"][1]
        wrong = {census.edge(victim["code"], "seat", "canonical")}
        result = census.report(population, natural(population["entities"], wrong))
        donors = result["roles"]["validation"]["donors"]
        self.assertNotIn(victim["code"], donors.values())
        codes = {e["code"] for e in population["entities"] if e["role"] == "validation"}
        self.assertTrue(set(donors.values()) <= codes)
        self.assertEqual(donors[population["entities"][0]["code"]],
                         population["entities"][2]["code"])

    def test_small_roles_are_infeasible_and_the_counts_are_donor_eligible_entities(self):
        result = census.report(self.population(), natural(self.population()["entities"]))
        self.assertEqual(result["donor_eligible_by_role"],
                         {role: 6 for role, _ in census.ROLES})
        self.assertEqual(result["verdict"], "infeasible")

    def test_a_census_that_misses_a_prompt_is_refused(self):
        population = self.population()
        first = natural(population["entities"])
        first.pop(next(iter(first)))
        with self.assertRaisesRegex(ValueError, "exactly the frozen prompts"):
            census.report(population, first)


class Shards(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.entities = [entity(i) for i in range(5)]
        self.population_path = self.root / "population.json"
        self.population_path.write_text(json.dumps({"entities": self.entities}))

    def test_shards_partition_the_prompts_in_order(self):
        bodies = census.protocols(self.population_path, "/models/x", 3)
        listed = [r["edge_id"] for b in bodies for r in b["rows"]]
        self.assertEqual(listed, [r["edge_id"] for r in census.rows({"entities": self.entities})])
        self.assertEqual(len(listed), 20)
        self.assertTrue(all(b["continuation_tokens"] == 1 for b in bodies))
        self.assertTrue(all(b["stage"] == "natural_only_census" for b in bodies))

    def shard(self, name, lines, **changes):
        directory = self.root / name
        directory.mkdir(exist_ok=True)
        with open(directory / "natural.jsonl", "w", encoding="utf-8") as handle:
            for edge_id, token in lines.items():
                handle.write(json.dumps({"edge_id": edge_id, "continuation": [token]}) + "\n")
        manifest = {"schema": census.RUNNER_MANIFEST_SCHEMA, "status": "complete",
                    "stage": "natural_only_census", "interventions": 0, "observers": 0,
                    "rows": len(lines), "protocol_sha256": f"sha256:{name}",
                    "plan_sha256": "sha256:plan", "executable_sha256": "sha256:exe",
                    "population_sha256": census.file_sha(self.population_path),
                    "lines_sha256": census.file_sha(directory / "natural.jsonl")}
        manifest.update(changes)
        (directory / "manifest.json").write_text(json.dumps(manifest))
        return directory

    def test_complete_natural_only_shards_are_merged_and_anything_else_refused(self):
        first = natural(self.entities)
        items = list(first.items())
        a, b = self.shard("a", dict(items[:10])), self.shard("b", dict(items[10:]))
        self.assertEqual(census.load_natural([a, b], self.population_path), first)
        with self.assertRaisesRegex(ValueError, "run twice"):
            census.load_natural([a, a], self.population_path)
        for changes, pattern in (({"status": "in_progress"}, "complete census shard"),
                                 ({"interventions": 1}, "natural-only"),
                                 ({"observers": 2}, "natural-only"),
                                 ({"stage": "replay"}, "natural-only"),
                                 ({"rows": 3}, "row count"),
                                 ({"population_sha256": "sha256:x"}, "not run on this"),
                                 ({"lines_sha256": "sha256:x"}, "do not match")):
            bad = self.shard("bad", dict(items[:10]), **changes)
            with self.subTest(changes=changes):
                with self.assertRaisesRegex(ValueError, pattern):
                    census.load_natural([bad, b], self.population_path)


class FreezeIndex(unittest.TestCase):
    """The census is bound to its population, shard protocols and script."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.entities = [entity(i) for i in range(6)]
        self.population_path = self.root / "population.json"
        self.population_path.write_text(json.dumps({"entities": self.entities}))
        self.bodies = census.protocols(self.population_path, "/models/x", 2)
        for body in self.bodies:
            (self.root / f"census-protocol-{body['shard']}.json").write_text(
                json.dumps(body, sort_keys=True) + "\n")
        self.freeze_path = self.root / "census-freeze.json"
        self.executable = self.root / "runner"
        self.executable.write_text("binary")
        self.freeze_path.write_text(json.dumps(census.freeze_index(
            self.population_path, "/models/x", 2, self.root, self.executable)))
        self.runs = self.root / "runs"
        self.runs.mkdir()
        self.index = census.check_freeze(self.freeze_path)

    def run_shards(self, changes=None):
        changes = changes or {}
        first = natural(self.entities)
        directories = []
        for body in self.bodies:
            directory = self.runs / f"census-{body['shard']}"
            directory.mkdir(exist_ok=True)
            lines = [{"edge_id": r["edge_id"], "continuation": [first[r["edge_id"]]]}
                     for r in body["rows"]]
            with open(directory / "natural.jsonl", "w", encoding="utf-8") as handle:
                for line in lines:
                    handle.write(json.dumps(line) + "\n")
            manifest = {
                "schema": census.RUNNER_MANIFEST_SCHEMA, "status": "complete",
                "stage": "natural_only_census", "interventions": 0, "observers": 0,
                "rows": len(lines), "plan_sha256": "sha256:plan",
                "executable_sha256": census.file_sha(self.executable),
                "protocol_sha256": self.index["protocols"][
                    f"census-protocol-{body['shard']}.json"],
                "population_sha256": census.file_sha(self.population_path),
                "lines_sha256": census.file_sha(directory / "natural.jsonl")}
            manifest.update(changes.get(body["shard"], {}))
            (directory / "manifest.json").write_text(json.dumps(manifest))
            directories.append(directory)
        return directories

    def test_shards_run_under_the_frozen_protocols_are_admitted(self):
        first = census.load_natural(self.run_shards(), self.population_path, self.index)
        self.assertEqual(len(first), 24)

    def test_a_shard_run_under_another_protocol_is_refused(self):
        directories = self.run_shards({1: {"protocol_sha256": "sha256:other"}})
        with self.assertRaisesRegex(ValueError, "frozen protocols"):
            census.load_natural(directories, self.population_path, self.index)

    def test_shards_from_two_executables_or_plans_are_refused(self):
        for field in ("executable_sha256", "plan_sha256"):
            directories = self.run_shards({1: {field: "sha256:other"}})
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, "more than one plan or executable"):
                    census.load_natural(directories, self.population_path, self.index)

    def test_a_run_by_another_executable_or_with_no_identity_is_refused(self):
        other = {0: {"executable_sha256": "sha256:other"},
                 1: {"executable_sha256": "sha256:other"}}
        with self.assertRaisesRegex(ValueError, "frozen executable"):
            census.load_natural(self.run_shards(other), self.population_path, self.index)
        absent = {0: {"executable_sha256": None, "plan_sha256": None},
                  1: {"executable_sha256": None, "plan_sha256": None}}
        with self.assertRaisesRegex(ValueError, "more than one plan or executable"):
            census.load_natural(self.run_shards(absent), self.population_path, self.index)

    def test_a_second_complete_run_of_a_shard_is_seen_and_refused(self):
        self.run_shards()
        again = self.runs / "census-1-again"
        again.mkdir()
        for name in ("natural.jsonl", "manifest.json"):
            (again / name).write_bytes((self.runs / "census-1" / name).read_bytes())
        complete, incomplete = census.scan(self.runs)
        self.assertEqual(len(complete), 3)
        self.assertEqual(incomplete, [])
        with self.assertRaisesRegex(ValueError, "run twice|each once"):
            census.load_natural(complete, self.population_path, self.index)

    def test_incomplete_attempts_are_listed_and_empty_directories_ignored(self):
        self.run_shards()
        partial = self.runs / "incomplete-census-0-123"
        partial.mkdir()
        (partial / "natural.jsonl.partial").write_text("")
        (self.runs / "empty").mkdir()
        complete, incomplete = census.scan(self.runs)
        self.assertEqual([d.name for d in complete], ["census-0", "census-1"])
        self.assertEqual(incomplete, ["incomplete-census-0-123"])

    def test_a_prompt_with_more_than_the_registered_tokens_is_refused(self):
        directories = self.run_shards()
        lines = (directories[0] / "natural.jsonl").read_text().splitlines()
        record = json.loads(lines[0])
        record["continuation"] = record["continuation"] + [5]
        (directories[0] / "natural.jsonl").write_text("\n".join([json.dumps(record)] + lines[1:]) + "\n")
        manifest = json.loads((directories[0] / "manifest.json").read_text())
        manifest["lines_sha256"] = census.file_sha(directories[0] / "natural.jsonl")
        (directories[0] / "manifest.json").write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "more or fewer tokens"):
            census.load_natural(directories, self.population_path, self.index)

    def test_a_changed_population_protocol_script_or_requirement_breaks_the_freeze(self):
        with mock.patch.dict(census.TARGET, {"validation": 1}):
            with self.assertRaisesRegex(ValueError, "requirements changed"):
                census.check_freeze(self.freeze_path)
        with mock.patch.object(census, "file_sha", side_effect=lambda p: "sha256:x"):
            with self.assertRaisesRegex(ValueError, "script changed"):
                census.check_freeze(self.freeze_path)
        protocol = self.root / "census-protocol-1.json"
        body = json.loads(protocol.read_text())
        body["rows"][0]["token_ids"] = [2, 3]
        protocol.write_text(json.dumps(body, sort_keys=True) + "\n")
        with self.assertRaisesRegex(ValueError, "frozen derivation"):
            census.check_freeze(self.freeze_path)
        self.population_path.write_text(json.dumps({"entities": self.entities[:5]}))
        with self.assertRaisesRegex(ValueError, "population changed"):
            census.check_freeze(self.freeze_path)


class WordTokenizer:
    def __init__(self, glued=()):
        self.ids, self.glued = {}, set(glued)

    def encode(self, text, add_special_tokens=True):
        merged = []
        for word in text.split():
            if word in self.glued and merged:
                merged[-1] += " " + word
            else:
                merged.append(word)
        return SimpleNamespace(ids=[1] + [self.ids.setdefault(w, len(self.ids) + 2)
                                          for w in merged])


class Freeze(unittest.TestCase):
    def freeze(self, approved, glued=()):
        with tempfile.TemporaryDirectory() as name:
            ontology = Path(name) / "ontology.json"
            ontology.write_text(json.dumps({"capped_region_entities": approved}))
            tokenizer = Path(name) / "tokenizer.json"
            tokenizer.write_text("{}")
            fake = SimpleNamespace(Tokenizer=SimpleNamespace(
                from_file=lambda _path: WordTokenizer(glued)))
            with mock.patch.dict("sys.modules", {"tokenizers": fake}):
                return census.freeze(ontology, tokenizer)

    def approved(self, count):
        return [{"code": f"C{i:03d}.01", "region": f"Region{i}", "country_code": f"C{i:03d}",
                 "country": f"Country{i}", "continent": "EU", "seat": f"Seat{i}",
                 "seat_aliases": [f"Seat{i}", f"Séat{i}"], "seat_population": 1000 * i}
                for i in range(count)]

    def test_every_approved_entity_gets_a_rank_a_role_and_four_prompts(self):
        body = self.freeze(self.approved(121))
        self.assertEqual(len(body["entities"]), 121)
        self.assertEqual(body["approved_entities"], 121)
        self.assertEqual(sum(body["roles"].values()), 121)
        self.assertEqual([e["rank"] for e in body["entities"]], list(range(121)))
        ranked = [e["code"] for e in body["entities"]]
        self.assertEqual(ranked, sorted(ranked, key=census.rank_key))
        first = body["entities"][0]
        self.assertEqual(len(first["cells"]), 4)
        self.assertEqual(len(first["cells"]["seat|canonical"]["accepted"]), 2)
        roles = [e["role"] for e in body["entities"]]
        self.assertEqual(roles, sorted(roles, key=[r for r, _ in census.ROLES].index))

    def test_roles_keep_the_design_proportions(self):
        body = self.freeze(self.approved(1210))
        self.assertEqual(body["roles"], dict(census.ROLES))

    def test_an_entity_failing_under_the_final_templates_is_recorded_not_replaced(self):
        approved = self.approved(10)
        body = self.freeze(approved, glued={"Seat3"})
        self.assertEqual(len(body["entities"]), 9)
        self.assertEqual([e["region"] for e in body["excluded_under_final_templates"]],
                         ["Region3"])
        self.assertEqual(body["excluded_under_final_templates"][0]["exclusion_reasons"],
                         ["prompt_answer_boundary_retokenized"])

    def test_an_answer_whose_token_or_first_word_is_a_function_word_is_excluded(self):
        approved = self.approved(6)
        approved[1].update({"seat": "It", "seat_aliases": ["It"]})          # token and word
        approved[2].update({"seat": "Al-Kut", "seat_aliases": ["Al-Kut"]})  # hyphenated article
        approved[3].update({"seat": "Itza", "seat_aliases": ["Itza"]})      # merely starts alike
        body = self.freeze(approved)
        reasons = {e["region"]: e["exclusion_reasons"]
                   for e in body["excluded_under_final_templates"]}
        self.assertEqual(set(reasons), {"Region1", "Region2"})
        self.assertIn("accepted_token_is_a_function_word", reasons["Region1"])
        self.assertEqual(reasons["Region2"], ["answer_begins_with_a_function_word"])
        self.assertEqual(len(body["entities"]), 4)

    def test_the_two_relations_prompts_have_equal_length(self):
        for entry in self.freeze(self.approved(5))["entities"]:
            for family in census.FAMILIES:
                self.assertEqual(len(entry["cells"][f"seat|{family}"]["token_ids"]),
                                 len(entry["cells"][f"country|{family}"]["token_ids"]))


@unittest.skipUnless(POPULATION.exists(), "frozen population not present")
class FrozenPopulation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.population = json.loads(POPULATION.read_text(encoding="utf-8"))

    def test_it_is_the_approved_inventory_with_nothing_added(self):
        entities, excluded = (self.population["entities"],
                              self.population["excluded_under_final_templates"])
        self.assertEqual(self.population["approved_entities"], 1210)
        self.assertEqual(len(entities) + len(excluded), 1210)
        ontology = json.loads((ROOT / self.population["ontology"]["path"]).read_text())
        approved = {e["code"] for e in ontology["capped_region_entities"]}
        self.assertEqual({e["code"] for e in entities} | {e["code"] for e in excluded}, approved)

    def test_ranks_roles_prompt_lengths_and_token_sets_are_as_registered(self):
        entities = self.population["entities"]
        self.assertEqual([e["rank"] for e in entities], list(range(len(entities))))
        self.assertEqual(sum(self.population["roles"].values()), len(entities))
        for e in entities:
            for family in census.FAMILIES:
                seat, country = e["cells"][f"seat|{family}"], e["cells"][f"country|{family}"]
                self.assertEqual(len(seat["token_ids"]), len(country["token_ids"]))
                self.assertFalse(set(seat["accepted"]) & set(country["accepted"]))

    def test_no_answer_begins_with_or_is_credited_by_a_function_word(self):
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(
            "/Users/christopherhay/chris-models/gemma3-4b-it.vindex3/tokenizer.json") \
            if Path("/Users/christopherhay/chris-models/gemma3-4b-it.vindex3/tokenizer.json"
                    ).exists() else None
        for e in self.population["entities"]:
            for name in e["seat_aliases"] + [e["country"]]:
                self.assertFalse(census.begins_with_function_word(name), name)
        if tokenizer is None:
            self.skipTest("container tokenizer not present")
        first = self.population["entities"][0]
        for relation in census.RELATIONS:
            for family in census.FAMILIES:
                prompt = census.TEMPLATES[relation][family].format(subject=first["region"])
                stop = census.function_word_tokens(tokenizer, prompt)
                self.assertTrue(stop)
                for e in self.population["entities"]:
                    self.assertFalse(set(e["cells"][f"{relation}|{family}"]["accepted"]) & stop,
                                     e["region"])

    def test_the_frozen_index_still_describes_the_files_present(self):
        index = census.check_freeze(ROOT / "bench/gw-sg-construct-2/census-freeze.json")
        self.assertEqual(index["population"]["sha256"], census.file_sha(POPULATION))
        self.assertEqual(index["shards"], 16)

    def test_no_country_exceeds_the_cap(self):
        from collections import Counter
        counts = Counter(e["country_code"] for e in self.population["entities"])
        self.assertLessEqual(max(counts.values()), 10)


if __name__ == "__main__":
    unittest.main()
