"""Ladybug-backed Wikidata extraction: integration tests.

Pure-Python unit tests live in ``tests/test_wikidata_lbdb_unit.py`` and run
without ``ladybug`` or the source database. This module runs when ``ladybug``
is installed:

* subset write/read round-trips and ``--force`` overwrite tests run on
  ``tmp_path`` with no external database;
* full-graph tests run when ``LBUG_WIKIDATA_PATH`` points at a local
  ``wikidata.lbdb`` (and skip cleanly otherwise).
"""

import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

pytest.importorskip("ladybug", reason="ladybug package not installed")

import fetch_wikidata_properties as fwp  # noqa: E402
import wikidata_lbdb as WL  # noqa: E402


@pytest.fixture(scope="module")
def source_db_path():
    try:
        return WL.find_source_db(None)
    except FileNotFoundError as exc:
        pytest.skip(f"no wikidata.lbdb configured (set LBUG_WIKIDATA_PATH): {exc}")


@pytest.fixture(scope="module")
def source_conn(source_db_path):
    conn = WL.connect_readonly(source_db_path)
    yield conn
    conn.close()


@pytest.fixture(scope="module")
def counts(source_conn):
    return WL.property_counts(source_conn, [36, 30])


# ---------------------------------------------------------------------------
# Subset .lbdb write/read & overwrite semantics (no 10 GB source DB required)
# ---------------------------------------------------------------------------


def test_write_subset_roundtrip_including_fallback_literals(tmp_path):
    """write_subset preserves exact fetched pairs, including API/SPARQL fallbacks."""
    dest = tmp_path / "fetched.lbdb"
    fetched = {
        "capital": {"pid": "P36", "pairs": [["France", "Paris"], ["Japan", "Tokyo"]]},
        "date of birth": {"pid": "P569", "pairs": [["Albert Einstein", "1879"]]},
        "located in": {"pid": "P131", "pairs": [["Paris", "Île-de-France"]]},
    }
    stats = WL.write_subset(
        dest,
        fetched,
        prop_names={131: "located in the administrative territorial entity"},
    )
    assert stats == {"capital": 2, "date of birth": 1, "located in": 1}
    assert list(p.name for p in tmp_path.iterdir()) == ["fetched.lbdb"]

    back = WL.read_subset_pairs(dest)
    assert set(back) == {"capital", "date of birth", "located in"}
    assert back["capital"] == {
        "pid": "P36",
        "pairs": [["France", "Paris"], ["Japan", "Tokyo"]],
    }
    assert back["date of birth"] == {
        "pid": "P569",
        "pairs": [["Albert Einstein", "1879"]],
    }
    # Lookup by custom Triple.relation works even when PropInfo.name differs.
    loc = WL.read_subset_pairs(dest, relation="located in")
    assert loc == {"located in": {"pid": "P131", "pairs": [["Paris", "Île-de-France"]]}}


def test_write_subset_refuses_existing_unless_force(tmp_path):
    dest = tmp_path / "subset.lbdb"
    WL.write_subset(dest, {"capital": {"pid": "P36", "pairs": [["France", "Paris"]]}})

    with pytest.raises(FileExistsError):
        WL.write_subset(
            dest,
            {"capital": {"pid": "P36", "pairs": [["Germany", "Berlin"]]}},
            force=False,
        )
    assert WL.read_subset_pairs(dest)["capital"]["pairs"] == [["France", "Paris"]]

    WL.write_subset(
        dest,
        {"capital": {"pid": "P36", "pairs": [["Germany", "Berlin"]]}},
        force=True,
    )
    assert WL.read_subset_pairs(dest)["capital"]["pairs"] == [["Germany", "Berlin"]]


# ---------------------------------------------------------------------------
# Catalog parity (requires LBUG_WIKIDATA_PATH)
# ---------------------------------------------------------------------------


def test_property_catalog_covers_script_pids(source_conn):
    props = dict(WL.list_properties(source_conn))
    assert len(props) > 10_000
    assert props[36] == "capital"
    assert props[30] == "continent"
    assert props[37] == "official language"
    assert props[31] == "instance of"


def test_fetch_properties_from_lbdb_applies_range_and_skip_filter(source_db_path):
    props = fwp.fetch_properties_from_lbdb(str(source_db_path), max_id=2000)
    assert 500 < len(props) < 2000
    assert props["P17"] == "country"
    assert props["P30"] == "continent"
    for pid, label in props.items():
        assert pid.startswith("P")
        assert 1 <= int(pid[1:]) <= 2000
        assert not fwp.should_skip(label)


def test_counts_are_positive_for_core_relations(counts):
    assert counts[36] > 1_000
    assert counts[30] > 1_000


# ---------------------------------------------------------------------------
# Pair sampling: shape + quality (same contract as the JSON path)
# ---------------------------------------------------------------------------


def test_fetch_pairs_shape_and_quality(source_conn, counts):
    pairs = WL.fetch_pairs(source_conn, 36, limit=10, count=counts[36])
    assert 0 < len(pairs) <= 10
    seen = set()
    for pair in pairs:
        assert isinstance(pair, list) and len(pair) == 2
        subj, obj = pair
        assert isinstance(subj, str) and isinstance(obj, str)
        assert WL.is_good_label(subj) and WL.is_good_label(obj)
        assert (subj, obj) not in seen
        seen.add((subj, obj))


def test_fetch_pairs_empty_for_unknown_pid(source_conn):
    assert WL.fetch_pairs(source_conn, 999999, limit=10, count=0) == []


def test_known_fact_france_paris(source_conn):
    """Entity-anchored query (ART index on name) — deterministic known answer."""
    result = source_conn.execute(
        "MATCH (s:wikidata_node)-[r:wikidata_rel]->(o:wikidata_node) "
        "WHERE s.name = 'France' AND r.property = 36 "
        "RETURN DISTINCT o.name"
    )
    objects = set()
    while result.has_next():
        objects.add(result.get_next()[0])
    result.close()
    assert "Paris" in objects


# ---------------------------------------------------------------------------
# Source -> subset .lbdb round-trip
# ---------------------------------------------------------------------------


def test_export_roundtrip(source_conn, tmp_path):
    dest = tmp_path / "subset.lbdb"
    stats = WL.export_subset(
        source_conn,
        dest,
        {36: "capital", 30: "continent"},
        max_per_relation=10,
    )
    assert stats["capital"] == 10
    assert stats["continent"] == 10

    tables = WL.connect_readonly(dest)
    try:
        result = tables.execute("CALL show_tables() RETURN name")
        names = set()
        while result.has_next():
            names.add(result.get_next()[0])
        result.close()
    finally:
        tables.close()
    assert {"PropInfo", "Entity", "Triple"} <= names

    back = WL.read_subset_pairs(dest)
    assert set(back) == {"capital", "continent"}
    for data in back.values():
        assert data["pid"].startswith("P")
        assert len(data["pairs"]) == 10
        for subj, obj in data["pairs"]:
            assert WL.is_good_label(subj) and WL.is_good_label(obj)


def test_subset_json_shape_matches_pipeline(tmp_path, source_conn):
    """Derived-db reads come back in the wikidata_triples.json relation shape."""
    dest = tmp_path / "shaped.lbdb"
    WL.export_subset(source_conn, dest, {36: "capital"}, max_per_relation=5)
    back = WL.read_subset_pairs(dest, relation="capital")
    assert list(back) == ["capital"]
    assert back["capital"]["pid"] == "P36"
    assert len(back["capital"]["pairs"]) == 5
