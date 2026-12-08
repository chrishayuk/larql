"""GW-SG-BRIDGE-1/1B protocol builder: draft, seal and the refusals around them."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import gwsgbridge1_analysis as analysis
import gwsgbridge1_population as population
import gwsgbridge1_preregister as preregister
from test_gwsgbridge1_population import synthetic

PLAN = "sha256:plan"


def write_run(directory: Path, stage: str, lines_name: str, lines: list[dict], **manifest):
    """A run directory as the runner leaves it on completion."""
    directory.mkdir(exist_ok=True)
    with open(directory / lines_name, "w", encoding="utf-8") as handle:
        for line in lines:
            handle.write(json.dumps(line) + "\n")
    body = {"schema": preregister.MANIFEST_SCHEMA, "stage": stage, "status": "complete",
            "lines_sha256": preregister.file_sha(directory / lines_name),
            "plan_sha256": PLAN, "rows": len(lines)}
    body.update(manifest)
    (directory / "manifest.json").write_text(json.dumps(body))


def natural_arm(record: dict) -> dict:
    return {"continuation": list(record["candidates"]["own"]) + [5],
            "logit_sha256": ["sha256:" + record["edge_id"]],
            "carrier_sha256": "sha256:carrier-" + record["edge_id"], "firings": 0}


class Workspace:
    """A frozen input, a container, a document, a draft and its census on disk."""

    def __init__(self, variant="1b", answers=None):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.root = root
        self.input = root / "input.jsonl"
        self.input.write_text(
            "\n".join(json.dumps(r) for r in synthetic(answers=answers)) + "\n")
        self.container = root / "model.vindex3"
        self.container.mkdir()
        for name in preregister.CONTAINER_FILES:
            (self.container / name).write_text(name)
        self.document = root / "protocol.md"
        self.document.write_text("the protocol")
        self.executable = root / "runner"
        self.executable.write_text("binary")
        self.draft_path = root / "draft.json"
        draft = preregister.draft(self.input, str(self.container), variant)
        self.draft_path.write_text(json.dumps(draft, sort_keys=True) + "\n")
        self.records = preregister.records_for(draft)
        # The fixture's own draft stands in for the registered one.
        self.pin = mock.patch.dict(preregister.REGISTERED_DRAFT,
                                   {variant: preregister.digest(draft)})
        self.pin.start()
        self.census = root / "census"
        self.write_census()

    def write_census(self, lines=None, **manifest):
        if lines is None:
            lines = [{"edge_id": r["edge_id"], "N": natural_arm(r)} for r in self.records]
        manifest.setdefault("protocol_sha256", preregister.file_sha(self.draft_path))
        write_run(self.census, "census", "natural.jsonl", lines, **manifest)

    def seal(self) -> Path:
        return self.seal_as("sealed.json")

    def seal_as(self, name: str) -> Path:
        sealed = preregister.seal(self.draft_path, self.executable, self.census, self.document)
        path = self.root / name
        path.write_text(json.dumps(sealed, sort_keys=True) + "\n")
        return path

    def close(self):
        self.pin.stop()
        self.temp.cleanup()


class Draft(unittest.TestCase):
    def setUp(self):
        self.work = Workspace()
        self.addCleanup(self.work.close)
        self.draft = json.loads(self.work.draft_path.read_text())

    def test_a_draft_is_valid_names_its_variant_and_carries_no_seal(self):
        preregister.validate(self.draft)
        self.assertEqual((self.draft["status"], self.draft["variant"]), ("draft", "1b"))
        self.assertEqual(len(self.draft["rows"]), 2 * 15 * 2 * 2)
        self.assertTrue(all(self.draft.get(f) is None for f in preregister.SEAL_FIELDS))
        self.assertEqual(self.draft["permutation"], preregister.permutation())

    def test_a_half_sealed_protocol_is_refused(self):
        self.draft["status"] = "sealed"
        with self.assertRaisesRegex(ValueError, "seal fields"):
            preregister.validate(self.draft)

    def test_a_donor_outside_the_executed_rows_is_refused(self):
        self.draft["rows"] = self.draft["rows"][1:]
        with self.assertRaisesRegex(ValueError, "donor outside"):
            preregister.validate(self.draft)


class Seal(unittest.TestCase):
    def setUp(self):
        self.work = Workspace()
        self.addCleanup(self.work.close)

    def test_the_seal_binds_document_code_sets_container_executable_and_census(self):
        sealed = json.loads(self.work.seal().read_text())
        preregister.validate(sealed)
        self.assertEqual(sealed["executable_sha256"], preregister.file_sha(self.work.executable))
        self.assertEqual(sealed["plan_sha256"], PLAN)
        self.assertEqual(sealed["document"]["sha256"], preregister.file_sha(self.work.document))
        self.assertEqual(sealed["parameters"]["delta"], analysis.DELTA)
        self.assertEqual(set(sealed["scripts"]), set(preregister.SCRIPTS))
        self.assertEqual(set(sealed["container_identity"]), set(preregister.CONTAINER_FILES))
        self.assertEqual(sealed["natural_census"]["sha256"],
                         preregister.file_sha(self.work.census / "natural.jsonl"))
        record = sealed["records"][0]
        self.assertEqual(set(record["sets"]), set(population.SCORING_SETS))
        self.assertEqual(record["donors"], sealed["rows"][0]["donors"])
        self.assertEqual(preregister.verify_seal(sealed), sealed["records"])

    def test_sealed_scoring_sets_use_the_short_answers(self):
        # Two capitals share a first token and differ after it: they collide
        # under the short-answer rule and would not under the full one.
        work = Workspace(answers={("v03", "capital"): [42, 1], ("v04", "capital"): [42, 2]})
        self.addCleanup(work.close)
        sealed = json.loads(work.seal().read_text())
        record = next(r for r in sealed["records"] if r["edge_id"] == "v03-capital-canonical")
        self.assertEqual(record["candidates"]["own"], [42])
        self.assertEqual(record["candidates"]["ent"], [42])
        self.assertEqual((record["sets"]["S-E"], record["sets"]["S-X"]), (False, False))

    def test_a_census_run_on_another_draft_is_refused(self):
        self.work.write_census(protocol_sha256="sha256:other")
        with self.assertRaisesRegex(ValueError, "not run on this draft"):
            self.work.seal()

    def test_an_incomplete_or_edited_census_is_refused(self):
        self.work.write_census(status="in_progress")
        with self.assertRaisesRegex(ValueError, "complete census"):
            self.work.seal()
        self.work.write_census()
        with open(self.work.census / "natural.jsonl", "a") as handle:
            handle.write("\n")
        with self.assertRaisesRegex(ValueError, "do not match"):
            self.work.seal()
        (self.work.census / "manifest.json").unlink()
        with self.assertRaisesRegex(ValueError, "did not complete"):
            self.work.seal()

    def test_a_census_that_misses_or_reorders_rows_is_refused(self):
        lines = [{"edge_id": r["edge_id"], "N": natural_arm(r)} for r in self.work.records]
        self.work.write_census(lines=lines[1:])
        with self.assertRaisesRegex(ValueError, "rows in order"):
            self.work.seal()
        self.work.write_census(lines=[lines[1], lines[0]] + lines[2:])
        with self.assertRaisesRegex(ValueError, "rows in order"):
            self.work.seal()

    def test_a_census_without_coverage_is_not_sealed(self):
        lines = [{"edge_id": r["edge_id"], "N": natural_arm(r)} for r in self.work.records]
        for line in lines:
            if "language" in line["edge_id"] and line["edge_id"].startswith("t"):
                line["N"]["continuation"] = [9, 9]
        self.work.write_census(lines=lines)
        with self.assertRaisesRegex(ValueError, "coverage is short"):
            self.work.seal()

    def test_only_the_amended_variant_is_sealable(self):
        other = Workspace(variant="1")
        self.addCleanup(other.close)
        with self.assertRaisesRegex(ValueError, "not sealable"):
            other.seal()

    def test_a_draft_other_than_the_registered_one_is_not_sealed(self):
        with mock.patch.dict(preregister.REGISTERED_DRAFT, {"1b": "sha256:registered"}):
            with self.assertRaisesRegex(ValueError, "registered draft of its variant"):
                self.work.seal()

    def test_the_seal_itself_refuses_an_unregistered_draft_before_reading_the_census(self):
        # With no census present, a seal that skipped its own draft check
        # would stop at the census instead. It must stop at the draft.
        (self.work.census / "manifest.json").unlink()
        (self.work.census / "natural.jsonl").unlink()
        with mock.patch.dict(preregister.REGISTERED_DRAFT, {"1b": "sha256:registered"}):
            with self.assertRaisesRegex(ValueError, "registered draft of its variant"):
                self.work.seal()
        with self.assertRaisesRegex(ValueError, "did not complete"):
            self.work.seal()

    def test_the_registered_draft_is_the_one_on_disk(self):
        self.work.pin.stop()
        try:
            path = preregister.HERE.parent / "bench/gw-sg-bridge-1/gwsgbridge1b-protocol.draft.json"
            self.assertEqual(preregister.file_sha(path), preregister.REGISTERED_DRAFT["1b"])
        finally:
            self.work.pin.start()

    def test_a_hand_edited_draft_is_not_sealed(self):
        draft = json.loads(self.work.draft_path.read_text())
        draft["address"]["layer"] = 5
        self.work.draft_path.write_text(json.dumps(draft, sort_keys=True) + "\n")
        self.work.write_census()
        with self.assertRaisesRegex(ValueError, "registered derivation"):
            self.work.seal()

    def test_a_sealed_protocol_cannot_be_sealed_again(self):
        path = self.work.seal()
        with self.assertRaisesRegex(ValueError, "only a draft"):
            preregister.seal(path, self.work.executable, self.work.census, self.work.document)


class VerifySeal(unittest.TestCase):
    def setUp(self):
        self.work = Workspace()
        self.addCleanup(self.work.close)
        self.sealed = json.loads(self.work.seal().read_text())

    def refused(self, pattern):
        with self.assertRaisesRegex(ValueError, pattern):
            preregister.verify_seal(self.sealed)

    def test_an_untouched_seal_verifies(self):
        self.assertEqual(preregister.verify_seal(self.sealed), self.sealed["records"])

    def test_a_draft_is_not_adjudicated(self):
        with self.assertRaisesRegex(ValueError, "requires a sealed"):
            preregister.verify_seal(json.loads(self.work.draft_path.read_text()))

    def test_every_registered_field_must_equal_its_derivation(self):
        edits = {
            "permutation": list(range(preregister.HIDDEN)),
            "address": {"layer": 5, "site": "attention"},
            "read": {"layer": 24, "head": 3},
            "continuation_tokens": 1,
            "candidate_token_ids": [1, 2, 3],
            "matching_rule": "continuation",
            "splits": ["test"],
        }
        for field, value in edits.items():
            original = self.sealed[field]
            self.sealed[field] = value
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    preregister.verify_seal(self.sealed)
            self.sealed[field] = original
        self.sealed["rows"][0]["token_ids"] = [2, 3]
        self.refused("registered derivation: rows")

    def test_a_protocol_rederived_from_another_input_is_refused(self):
        # A copy of the input with other answers, and every field, hash and
        # manifest rebuilt to be self-consistent with it.
        rows = [json.loads(line) for line in self.work.input.read_text().splitlines()]
        for row in rows:
            row["semantic_edge"]["target_token_ids"] = [row["semantic_edge"]["target_token_ids"][0] + 7]
        other = self.work.root / "other.jsonl"
        other.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        forged = preregister.draft(other, str(self.work.container), "1b")
        sealed = dict(self.sealed)
        sealed.update({k: v for k, v in forged.items() if k not in preregister.SEAL_FIELDS})
        sealed["status"] = "sealed"
        sealed["draft_sha256"] = preregister.digest(forged)
        sealed["records"] = json.loads(json.dumps(preregister.records_for(forged)))
        self.work.write_census(protocol_sha256=preregister.digest(forged))
        sealed["natural_census"]["manifest_sha256"] = preregister.file_sha(
            self.work.census / "manifest.json")
        self.sealed = sealed
        self.refused("registered draft of its variant")

    def test_both_container_index_files_are_bound(self):
        (self.work.container / "system_graph.json").write_text("other graph")
        self.refused("container changed")

    def test_an_unregistered_field_is_refused(self):
        self.sealed["note"] = "extra"
        self.refused("unregistered fields")

    def test_a_wrong_draft_hash_is_refused(self):
        self.sealed["draft_sha256"] = "sha256:garbage"
        self.refused("draft hash")

    def test_a_changed_document_or_script_is_refused(self):
        self.work.document.write_text("edited")
        self.refused("document changed")
        self.work.document.write_text("the protocol")
        self.sealed["scripts"]["gwsgbridge1_analysis.py"] = "sha256:old"
        self.refused("script changed")

    def test_a_missing_script_binding_is_refused(self):
        del self.sealed["scripts"]["gwsgbridge1_report.py"]
        self.refused("script list changed")

    def test_a_changed_input_is_refused(self):
        with open(self.work.input, "a") as handle:
            handle.write("\n")
        self.refused("registered derivation: input")

    def test_a_changed_parameter_or_numpy_is_refused(self):
        changed = {**analysis.PARAMETERS, "delta": 0.05}
        with mock.patch.object(analysis, "PARAMETERS", changed):
            self.refused("parameters changed")
        self.sealed["numpy_version"] = "0.0"
        self.refused("numpy version")

    def test_a_changed_container_is_refused(self):
        (self.work.container / "index.json").write_text("other weights")
        self.refused("container changed")
        (self.work.container / "index.json").write_text("index.json")
        self.sealed["container_identity"]["index.json"] = "sha256:constant"
        self.refused("container changed")

    def test_a_changed_or_repointed_census_is_refused(self):
        self.sealed["natural_census"]["manifest_sha256"] = "sha256:garbage"
        self.refused("census changed since the seal")
        sealed = json.loads(self.work.seal().read_text())
        copy = self.work.root / "copy"
        copy.mkdir()
        (copy / "natural.jsonl").write_bytes((self.work.census / "natural.jsonl").read_bytes())
        sealed["natural_census"]["path"] = str(copy / "natural.jsonl")
        with self.assertRaisesRegex(ValueError, "did not complete"):
            preregister.verify_seal(sealed)
        with open(self.work.census / "natural.jsonl", "a") as handle:
            handle.write("\n")
        self.sealed = json.loads(json.dumps(sealed))
        self.sealed["natural_census"]["path"] = str(self.work.census / "natural.jsonl")
        self.refused("do not match their manifest")

    def test_a_plan_that_is_not_the_census_plan_is_refused(self):
        self.sealed["plan_sha256"] = "sha256:other"
        self.refused("not the census plan")

    def test_changed_scoring_sets_or_donors_are_refused(self):
        self.sealed["records"][0]["sets"]["S-X"] = not self.sealed["records"][0]["sets"]["S-X"]
        self.refused("scoring sets or donor maps")
        self.sealed["records"][0]["donors"]["R"] = self.sealed["records"][1]["edge_id"]
        self.refused("disagree on donors")

    def test_records_out_of_order_are_refused(self):
        self.sealed["records"][0], self.sealed["records"][1] = (
            self.sealed["records"][1], self.sealed["records"][0])
        self.refused("do not match the executed rows")


if __name__ == "__main__":
    unittest.main()
