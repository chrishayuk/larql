"""GW-SG-BRIDGE-1 donor maps and scoring sets, on synthetic rows and the frozen cohort."""
import copy
import unittest
from pathlib import Path

import gwsgbridge1_population as population

FROZEN = Path(__file__).resolve().parents[1] / "bench/gw-v2/gemma3-4b-it-phase1/input.jsonl"
RELATIONS = ("capital", "currency", "language")
FAMILY_LAST = {"canonical": 563, "question": 236787}


def synthetic(subjects_per_split=15, splits=("validation", "test"), answers=None,
              donor_shift=None):
    """A crossed cohort with a cyclic entity map and one distinct answer per cell.

    `donor_shift` maps a prompt family to its cyclic donor offset, so one
    subject's rows can draw on different donor subjects, as in the frozen map.
    """
    donor_shift = donor_shift or {}
    rows = []
    for split in splits:
        names = [f"{split[:1]}{i:02d}" for i in range(subjects_per_split)]
        for r, relation in enumerate(RELATIONS):
            for family, last in FAMILY_LAST.items():
                for i, subject in enumerate(names):
                    donor = names[(i + donor_shift.get(family, 1)) % len(names)]
                    answer = [1000 + 100 * r + i + (500 if split == "test" else 0), 7]
                    if answers:
                        answer = answers.get((subject, relation), answer)
                    rows.append({
                        "edge_id": f"{subject}-{relation}-{family}",
                        "split": split,
                        "subject_id": subject,
                        "prompt": {"token_ids": [2, 10 + r, i, last]},
                        "semantic_edge": {
                            "relation": relation,
                            "prompt_semantic_family": family,
                            "target_continuation_token_ids": answer,
                            "target_token_ids": answer[:1],
                        },
                        "control_ids": [{
                            "kind": population.ENTITY_CONTROL_KIND,
                            "paired_edge_id": f"{donor}-{relation}-{family}",
                        }],
                    })
    return rows


class Collision(unittest.TestCase):
    def test_equal_and_prefix_collide_and_distinct_do_not(self):
        self.assertTrue(population.collide((1, 2), (1, 2)))
        self.assertTrue(population.collide((1,), (1, 2)))
        self.assertTrue(population.collide((1, 2, 3), (1, 2)))
        self.assertFalse(population.collide((1, 2), (1, 3)))


class Maps(unittest.TestCase):
    def test_donors_follow_the_cycle_and_the_frozen_entity_map(self):
        records = {r["edge_id"]: r for r in population.build(synthetic())}
        record = records["v03-capital-canonical"]
        self.assertEqual(record["donors"], {
            "R": "v03-currency-canonical",
            "E": "v04-capital-canonical",
            "X": "v04-currency-canonical",
        })
        self.assertEqual(record["donor_subject"], "v04")
        self.assertEqual(record["sets"], {"S-R": True, "S-E": True, "S-X": True})

    def test_shared_answers_leave_only_the_affected_sets(self):
        shared = {("v03", "capital"): [42, 7], ("v04", "capital"): [42, 7]}
        records = {r["edge_id"]: r for r in population.build(synthetic(answers=shared))}
        sets = records["v03-capital-canonical"]["sets"]
        self.assertEqual(sets, {"S-R": True, "S-E": False, "S-X": False})

    def test_a_prefix_overlap_is_a_collision(self):
        overlap = {("v03", "capital"): [42], ("v03", "currency"): [42, 9]}
        records = {r["edge_id"]: r for r in population.build(synthetic(answers=overlap))}
        self.assertFalse(records["v03-capital-canonical"]["sets"]["S-R"])

    def test_the_matching_rule_selects_the_annotation(self):
        records = population.build(synthetic())
        self.assertTrue(all(len(r["candidates"]["own"]) == 1 for r in records))
        records = population.build(synthetic(), rule="continuation")
        self.assertTrue(all(len(r["candidates"]["own"]) == 2 for r in records))
        with self.assertRaises(ValueError):
            population.build(synthetic(), rule="other")

    def test_refuses_a_reused_or_self_or_cross_split_entity_donor(self):
        rows = synthetic()
        reused = copy.deepcopy(rows)
        reused[0]["control_ids"][0]["paired_edge_id"] = reused[1]["control_ids"][0]["paired_edge_id"]
        with self.assertRaisesRegex(ValueError, "reused"):
            population.build(reused)
        own = copy.deepcopy(rows)
        own[0]["control_ids"][0]["paired_edge_id"] = own[0]["edge_id"]
        with self.assertRaisesRegex(ValueError, "leaves its cell"):
            population.build(own)
        crossed = copy.deepcopy(rows)
        crossed[0]["control_ids"][0]["paired_edge_id"] = "t01-capital-canonical"
        with self.assertRaisesRegex(ValueError, "crosses split"):
            population.build(crossed)

    def test_the_amended_variant_swaps_capital_and_language_and_drops_the_rest(self):
        records = {r["edge_id"]: r for r in population.build(synthetic(), variant="1b")}
        self.assertEqual({r["relation"] for r in records.values()}, {"capital", "language"})
        self.assertEqual(len(records), 2 * 15 * 2 * 2)
        self.assertEqual(records["v03-capital-canonical"]["donors"], {
            "R": "v03-language-canonical",
            "E": "v04-capital-canonical",
            "X": "v04-language-canonical",
        })
        self.assertEqual(records["v03-language-question"]["donors"]["R"], "v03-capital-question")
        with self.assertRaisesRegex(ValueError, "unknown variant"):
            population.build(synthetic(), variant="2")

    def test_refuses_a_relation_donor_with_another_final_token(self):
        rows = synthetic()
        rows[0]["prompt"]["token_ids"][-1] = 1
        with self.assertRaisesRegex(ValueError, "final token"):
            population.build(rows)


@unittest.skipUnless(FROZEN.exists(), "frozen GW-V2 input not present")
class FrozenCohort(unittest.TestCase):
    def test_scoring_sets_match_the_draft_table(self):
        records = population.build(population.load_rows(FROZEN))
        self.assertEqual(len(records), 666)
        sizes = population.set_sizes(records)
        expected = {
            ("validation", "capital"): (45, 45, 45, 45),
            ("validation", "currency"): (45, 42, 44, 32),
            ("validation", "language"): (45, 45, 40, 40),
            ("test", "capital"): (45, 45, 45, 43),
            ("test", "currency"): (45, 39, 44, 29),
            ("test", "language"): (45, 45, 42, 42),
        }
        for key, (n, s_r, s_e, s_x) in expected.items():
            self.assertEqual(sizes[key], {"n": n, "S-R": s_r, "S-E": s_e, "S-X": s_x}, key)

    def test_the_amended_variant_executes_sixty_rows_per_held_out_split(self):
        records = population.build(population.load_rows(FROZEN), variant="1b")
        sizes = population.set_sizes(records)
        self.assertEqual({k: v["n"] for k, v in sizes.items() if k[0] != "train"}, {
            ("validation", "capital"): 30, ("validation", "language"): 30,
            ("test", "capital"): 30, ("test", "language"): 30,
        })
        self.assertTrue(all(r["family"] in ("canonical", "question") for r in records))


if __name__ == "__main__":
    unittest.main()
