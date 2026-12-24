"""Pure-Python unit tests for the Ladybug Wikidata extraction helpers.

Runs without the ``ladybug`` package and without the 10 GB ``wikidata.lbdb``
source database. Covers label rules, hash-bucket threshold calibration,
source-path discovery, destination overwrite guards, ``write_resolved``,
property filtering parity, and verifying the default SPARQL/API/dump paths
remain untouched and free of top-level ``ladybug`` imports.
"""

import inspect
import json
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import fetch_wikidata_properties as fwp  # noqa: E402
import fetch_wikidata_triples as fwt  # noqa: E402
import ingest_wikidata_dump as iwd  # noqa: E402
import wikidata_lbdb as WL  # noqa: E402


# ---------------------------------------------------------------------------
# Single label rule shared with ingest_wikidata_dump
# ---------------------------------------------------------------------------


def test_is_good_label_is_single_implementation():
    assert WL.is_good_label is iwd.is_good_label


@pytest.mark.parametrize(
    "label,expected",
    [
        ("France", True),
        ("Paris", True),
        ("United States of America", True),
        ("", False),
        (None, False),
        ("12345", False),
        ("Q12345", False),
        ("Q999999", False),
        ("Category:Countries in Europe", False),
        ("Template:Infobox country", False),
        ("Module:Citation", False),
        ("AB123", False),
        ("one two three four five six seven", False),
        ("a" * 61, False),
    ],
)
def test_is_good_label_rules(label, expected):
    assert WL.is_good_label(label) is expected


# ---------------------------------------------------------------------------
# Hash-bucket threshold calibration
# ---------------------------------------------------------------------------


def test_calibrate_threshold_blind_fallback():
    assert WL._calibrate_threshold(None, 30) == 5
    assert WL._calibrate_threshold(0, 30) == 5
    assert WL._calibrate_threshold(-10, 30) == 5


def test_calibrate_threshold_bounds():
    # Small relation: scan all buckets.
    assert WL._calibrate_threshold(10, 30) == WL.HASH_BUCKETS
    # Huge relation: never drops below 1 bucket.
    assert WL._calibrate_threshold(100_000_000, 10) == 1
    # Intermediate relation scales proportionally.
    t = WL._calibrate_threshold(10_000, 25)
    assert 1 < t < WL.HASH_BUCKETS


# ---------------------------------------------------------------------------
# Source DB discovery (no machine-specific defaults)
# ---------------------------------------------------------------------------


def test_find_source_db_explicit_and_env(tmp_path, monkeypatch):
    monkeypatch.delenv("LBUG_WIKIDATA_PATH", raising=False)

    with pytest.raises(FileNotFoundError):
        WL.find_source_db(None)

    db_file = tmp_path / "wikidata.lbdb"
    db_file.write_bytes(b"placeholder")

    assert WL.find_source_db(db_file) == db_file

    missing = tmp_path / "does_not_exist.lbdb"
    monkeypatch.setenv("LBUG_WIKIDATA_PATH", str(db_file))
    # Explicit missing path must fail loudly instead of silently using env var.
    with pytest.raises(FileNotFoundError):
        WL.find_source_db(missing)

    # Env var works when explicit is None.
    assert WL.find_source_db(None) == db_file

    monkeypatch.setenv("LBUG_WIKIDATA_PATH", str(missing))
    with pytest.raises(FileNotFoundError):
        WL.find_source_db(None)


def test_no_machine_specific_paths_in_helper():
    src = (SCRIPTS_DIR / "wikidata_lbdb.py").read_text()
    assert "/home/" not in src
    assert "/Users/" not in src
    assert "shutil.rmtree" not in src


# ---------------------------------------------------------------------------
# Destination path safety guards (no recursive delete; explicit --force only)
# ---------------------------------------------------------------------------


def test_validate_dest_path_refuses_directory(tmp_path):
    target_dir = tmp_path / "data"
    target_dir.mkdir()
    sentinel = target_dir / "keep.txt"
    sentinel.write_text("do not delete")

    for force in (False, True):
        with pytest.raises(IsADirectoryError):
            WL.validate_dest_path(target_dir, force=force)
        with pytest.raises(IsADirectoryError):
            WL.write_subset(target_dir, {}, force=force)
        assert sentinel.exists() and sentinel.read_text() == "do not delete"


def test_validate_dest_path_refuses_existing_file_without_force(tmp_path):
    existing = tmp_path / "subset.lbdb"
    existing.write_bytes(b"existing")

    with pytest.raises(FileExistsError):
        WL.validate_dest_path(existing, force=False)
    with pytest.raises(FileExistsError):
        WL.write_subset(existing, {}, force=False)
    assert existing.read_bytes() == b"existing"

    # With force=True, a regular .lbdb file is allowed.
    WL.validate_dest_path(existing, force=True)


def test_validate_dest_path_refuses_non_lbdb_even_with_force(tmp_path):
    other = tmp_path / "notes.json"
    other.write_text("{}")

    with pytest.raises(ValueError):
        WL.validate_dest_path(other, force=True)
    with pytest.raises(ValueError):
        WL.write_subset(other, {}, force=True)
    assert other.read_text() == "{}"


# ---------------------------------------------------------------------------
# ingest_wikidata_dump.write_resolved
# ---------------------------------------------------------------------------


def test_write_resolved_output_shape(tmp_path):
    resolved = {
        "capital": [["France", "Paris"], ["Germany", "Berlin"]],
        "empty_rel": [],
        "property_P99999": [["Foo", "Bar"]],
    }
    summary = iwd.write_resolved(resolved, {"P36", "P99999"}, str(tmp_path))

    assert summary == {"capital": 2, "property_P99999": 1}
    assert not (tmp_path / "empty_rel.json").exists()

    cap = json.loads((tmp_path / "capital.json").read_text())
    assert cap == {
        "pid": "P36",
        "relation": "capital",
        "count": 2,
        "pairs": [["France", "Paris"], ["Germany", "Berlin"]],
    }

    unknown = json.loads((tmp_path / "property_P99999.json").read_text())
    assert unknown["pid"] == "P99999"
    assert unknown["count"] == 1

    combined = json.loads((tmp_path / "_combined.json").read_text())
    assert combined == {
        "capital": {"pid": "P36", "pairs": [["France", "Paris"], ["Germany", "Berlin"]]},
        "property_P99999": {"pid": "P99999", "pairs": [["Foo", "Bar"]]},
    }


# ---------------------------------------------------------------------------
# fetch_properties_from_lbdb filtering parity with fetch_properties
# ---------------------------------------------------------------------------


def test_fetch_properties_from_lbdb_matches_api_filter(tmp_path, monkeypatch):
    fake_db = tmp_path / "fake.lbdb"
    fake_db.write_bytes(b"")
    closed = []

    class _FakeConn:
        def close(self):
            closed.append(True)

    sample_rows = [
        (0, "zero"),
        (17, "country"),
        (18, "image"),
        (30, "continent"),
        (36, "capital"),  # skipped by pre-existing should_skip ("api" substring)
        (345, "IMDb ID"),
        (500, "location (historic)"),
        (501, "this label has more than four words in it"),
        (2000, "valid boundary"),
        (2001, "over range"),
        (12000, "far over range"),
    ]

    monkeypatch.setattr(WL, "find_source_db", lambda src: fake_db)
    monkeypatch.setattr(WL, "connect_readonly", lambda path: _FakeConn())
    monkeypatch.setattr(WL, "list_properties", lambda conn: sample_rows)

    props = fwp.fetch_properties_from_lbdb(str(fake_db), max_id=2000)
    assert props == {
        "P17": "country",
        "P30": "continent",
        "P2000": "valid boundary",
    }
    assert closed == [True]


# ---------------------------------------------------------------------------
# Helper formatting + SPARQL/API/dump paths remain untouched and default
# ---------------------------------------------------------------------------


def test_pairs_to_relation_dict():
    out = WL.pairs_to_relation_dict(36, "capital", [["France", "Paris"]])
    assert out == {
        "pid": "P36",
        "relation": "capital",
        "pairs": [["France", "Paris"]],
    }


def _script_source(name: str) -> str:
    return (SCRIPTS_DIR / name).read_text()


def test_sparql_paths_intact():
    triples_src = _script_source("fetch_wikidata_triples.py")
    assert "query.wikidata.org" in triples_src
    assert "SERVICE wikibase:label" in triples_src
    assert "wbsearchentities" in triples_src
    assert "def _fetch_via_sparql" in triples_src
    assert "def _fetch_via_api" in triples_src

    dump_src = _script_source("ingest_wikidata_dump.py")
    assert "def run_pass_1" in dump_src
    assert "def run_pass_2" in dump_src
    assert "latest-truthy.nt.gz" in dump_src


def test_lbdb_is_opt_in_not_default():
    """No top-level ladybug import: default runs never need the package."""
    for name in (
        "fetch_wikidata_triples.py",
        "fetch_wikidata_properties.py",
        "ingest_wikidata_dump.py",
    ):
        src = _script_source(name)
        assert "import ladybug" not in src
        assert "from ladybug" not in src
        assert "--from-lbdb" in src
    assert "--force" in _script_source("fetch_wikidata_triples.py")
    assert "import ladybug" in _script_source("wikidata_lbdb.py")


def test_top_properties_preserved():
    pids = [pid for pid, _ in fwt.TOP_PROPERTIES]
    assert len(pids) > 60
    assert "P36" in pids and "P30" in pids
    assert inspect.signature(fwt.fetch_triples_for_property).parameters.keys() >= {
        "pid",
        "label",
        "limit",
    }
