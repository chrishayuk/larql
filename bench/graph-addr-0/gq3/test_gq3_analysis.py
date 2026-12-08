"""Unit tests for the pure functions of gq3_analysis.py. Run: python3 -m pytest test_gq3_analysis.py -q"""
import numpy as np
import gq3_analysis as g


def test_unit_and_cos():
    a = np.array([[3.0, 4.0], [0.0, 0.0]])
    u = g.unit(a)
    assert np.allclose(u[0], [0.6, 0.8]) and np.all(u[1] == 0)
    assert np.allclose(g.cos_matrix(np.array([[1.0, 0.0]]), np.array([[2.0, 0.0], [0.0, 5.0], [-1.0, 0.0]])), [[1, 0, -1]])


def test_argmax_first_ties_allowed_and_nan():
    s = np.array([[0.5, 0.5, 0.1], [0.1, np.nan, 0.1], [0.9, 0.2, 0.3]])
    assert list(g.argmax_first(s)) == [0, 0, 0]
    assert list(g.argmax_first(s, [False, True, True])) == [1, 2, 2]


def test_two_way_interaction_removes_main_effects():
    rng = np.random.default_rng(0)
    e, r = rng.standard_normal((5, 1, 7)), rng.standard_normal((1, 4, 7))
    assert np.allclose(g.two_way_interaction(3.0 + e + r), 0)
    i = rng.standard_normal((5, 4, 7))
    out = g.two_way_interaction(3.0 + e + r + i)
    assert np.allclose(out.mean(axis=0), 0) and np.allclose(out.mean(axis=1), 0)
    assert np.allclose(out, g.two_way_interaction(i))


def test_lookup_baseline_majority_global_and_ties():
    pred = g.lookup_baseline(["x", "x", "y", "z", "z"], ["b", "b", "a", "a", "b"], ["x", "y", "z", "unseen"], ["a", "b"])
    assert pred == ["b", "a", "a", "b"]          # z ties -> first label; unseen -> global majority (b: 3 of 5)


def test_perm_p_formula():
    assert g.perm_p(1.0, np.array([0.0, 0.5, 1.0, 2.0])) == (1 + 2) / (1 + 4)
    assert g.perm_p(9.0, np.zeros(99)) == 1 / 100


def test_bootstrap_matrix_constant():
    c = np.ones((3, 5))
    b = g.bootstrap_matrix(c, 50, np.random.default_rng(1))
    assert b["over_sentences"] == [1.0, 1.0] and b["over_entities"] == [1.0, 1.0]


def test_interaction_statistics_detects_planted_pairs_only():
    rng = np.random.default_rng(2)
    pair = rng.standard_normal((16, 9, 40))
    noise = lambda: 0.5 * rng.standard_normal((16, 9, 40))
    res, _ = g.interaction_statistics(g.two_way_interaction(pair + noise()), g.two_way_interaction(pair + noise()), 500, np.random.default_rng(3))
    assert res["statistic"] > 0.5 and res["null_entity_permutation"]["p"] < 0.01 and res["null_relation_permutation"]["p"] < 0.01
    res, _ = g.interaction_statistics(g.two_way_interaction(noise()), g.two_way_interaction(noise()), 500, np.random.default_rng(3))
    assert res["null_entity_permutation"]["p"] > 0.01 and res["null_relation_permutation"]["p"] > 0.01


def test_object_reading_per_relation_and_interpretations():
    rng = np.random.default_rng(4)
    ne, nr, h = 12, 3, 30
    group = np.array([i // 3 for i in range(ne)])                     # entities in threes share an object
    full = (group[:, None] == group[None, :]) & ~np.eye(ne, dtype=bool)          # 12 sharing pairs
    few = np.zeros((ne, ne), bool); few[0, 1] = few[1, 0] = True                 # 1 sharing pair
    obj = rng.standard_normal((nr, 4, h))
    vec = np.stack([[obj[r, group[e]] for r in range(nr)] for e in range(ne)])
    mk = lambda base: g.two_way_interaction(base + 0.3 * rng.standard_normal((ne, nr, h)))
    _, c = g.interaction_statistics(mk(vec), mk(vec), 10, np.random.default_rng(5))
    out = g.object_reading(c, [full, full, few], ["a", "b", "c"], 500, np.random.default_rng(6))
    assert out["a"]["status"] == "available" and out["a"]["interpretation"] == "object-like"
    assert out["c"]["status"] == "unavailable" and out["c"]["interpretation"] == "unavailable" and out["c"]["p"] is None
    assert out["c"]["interpretation_unique_object_pairs"] == g.UNRESOLVED       # 10 entities have a unique object
    assert out["a"]["interpretation_unique_object_pairs"] is None              # none unique
    # pair-only data: the diagnostic is calibrated (about 1 in 100 seeds is positive at 0.01), so check the
    # rate over seeds rather than one draw
    pos = 0
    for seed in range(60):
        r2 = np.random.default_rng(100 + seed)
        mk2 = lambda base: g.two_way_interaction(base + 0.3 * r2.standard_normal((ne, nr, h)))
        uniq = r2.standard_normal((ne, nr, h))
        _, c = g.interaction_statistics(mk2(uniq), mk2(uniq), 10, np.random.default_rng(5))
        out = g.object_reading(c, [full], ["a"], 200, np.random.default_rng(6))
        assert out["a"]["interpretation"] in ("object-like", g.UNRESOLVED)     # available: never "unavailable", never "not object"
        pos += out["a"]["interpretation"] == "object-like"
    assert pos <= 4
    assert "address" not in repr(out).lower()


def test_relation_null_is_enumerated_when_small():
    rng = np.random.default_rng(7)
    pair = rng.standard_normal((16, 5, 40))
    noise = lambda: 0.3 * rng.standard_normal((16, 5, 40))
    res, _ = g.interaction_statistics(g.two_way_interaction(pair + noise()), g.two_way_interaction(pair + noise()), 300, np.random.default_rng(8))
    n = res["null_relation_permutation"]
    assert n["method"] == "enumerated" and n["arrangements_used"] == 120 and abs(n["p"] - 1 / 120) < 1e-12
    assert res["null_entity_permutation"]["method"] == "sampled"


def test_entity_references_centred_by_their_own_pool():
    class B: pass
    b = B(); b.ent_sorted = ["x", "y", "z"]
    b.a_ent = np.array([0, 0, 1, 1, 2, 2])
    xa = np.array([[1.0, 0], [3.0, 0], [0, 1.0], [0, 3.0], [9.0, 9.0], [9.0, 9.0]])
    carriers = np.array([True, False, True, False, True, False])
    refs = g.entity_references(b, xa, carriers, [0, 1])            # build entities 0 and 1 only
    mu = (xa[0] + xa[2]) / 2                                        # mean of the carriers of the build entities
    assert np.allclose(refs[0], xa[0] - mu) and np.allclose(refs[2], xa[4] - mu)
    refs_all = g.entity_references(b, xa, np.ones(6, bool), [0, 1])
    assert np.allclose(refs_all[0], xa[:2].mean(0) - xa[:4].mean(0))


def test_lookup_baseline_alphabetical_tie():
    assert g.lookup_baseline(["k", "k"], ["b", "a"], ["k"], ["a", "b"]) == ["a"]


# ---------------------------------------------------------------- round 2 (second review)

def test_perm_p_tie_tolerance():
    assert g.perm_p(1.0, np.array([1.0 - 1e-15, 0.0])) == (1 + 1) / (1 + 2)     # a tie within tolerance counts


def test_no_pair_effect_makes_every_interpretation_not_applicable():
    rng = np.random.default_rng(11)
    ne, nr, h = 12, 2, 20
    group = np.array([i // 3 for i in range(ne)])
    full = (group[:, None] == group[None, :]) & ~np.eye(ne, dtype=bool)
    few = np.zeros((ne, ne), bool); few[0, 1] = few[1, 0] = True
    _, c = g.interaction_statistics(g.two_way_interaction(rng.standard_normal((ne, nr, h))), g.two_way_interaction(rng.standard_normal((ne, nr, h))), 10, np.random.default_rng(5))
    out = g.object_reading(c, [full, few], ["a", "b"], 100, np.random.default_rng(6), pair_effect=False)
    for r in out.values():
        for key in ("interpretation", "interpretation_shared_object_pairs", "interpretation_unique_object_pairs"):
            assert r[key] in (None, g.NOT_APPLICABLE)
    assert out["a"]["status"] == "available" and out["a"]["difference"] is not None     # the numbers are kept
    assert "not object" not in repr(out).lower() and "address" not in repr(out).lower()


def test_bootstrap_coverage_on_known_accuracy():
    """400 independent 8 x 32 matrices with true accuracy 0.7: the 95% interval over sentences covers 0.7 in
    at least 88% (required). Coverage of the interval over entities is printed, with no criterion."""
    rng = np.random.default_rng(12)
    cov_s = cov_e = 0
    for _ in range(400):
        c = (rng.random((8, 32)) < 0.7).astype(float)
        b = g.bootstrap_matrix(c, 400, rng)
        cov_s += b["over_sentences"][0] <= 0.7 <= b["over_sentences"][1]
        cov_e += b["over_entities"][0] <= 0.7 <= b["over_entities"][1]
    print("bootstrap coverage over sentences", cov_s / 400, "over entities", cov_e / 400)
    assert cov_s / 400 >= 0.88


# ------------------------------------------------------------------ capture reader: fail-closed (r7)
# Each corruption below was accepted by the reader before r7 (third review) or is one it already refused;
# all must now end in a message that starts "REFUSED:", never in a result and never in another exception.
import copy, hashlib, json, pathlib, shutil
import pytest

PINS = {"layers": 2, "hidden": 4, "bank_sha256": None}
TOK = "ab" * 32


def _sha(b):
    return "sha256:" + hashlib.sha256(b).hexdigest()


def _bank(tmp, cells=None):
    cells = cells or [
        {"id": "c0", "kind": "evaluated", "entity": "Q1", "label": "A", "relation": "r1", "sentence": "s1", "tier": "build", "question": False,
         "subject_initial": False, "frame_novel": None, "final_token_unique": False, "objects": ["o"], "token_ids": [1, 2, 3], "n_tokens": 3,
         "subject_position": 1, "final_position": 2},
        {"id": "c1", "kind": "admission", "entity": "Q1", "label": "A", "sentence": "a1", "admission_kind": "carrier", "subject_initial": False,
         "ends_with_subject": False, "token_ids": [4, 5], "n_tokens": 2, "subject_position": 0, "final_position": 1}]
    raw = {"cells": cells, "relations": {"primary": ["r1"], "single_object": []}, "entities": {"build": ["Q1"], "heldout": []}, "tokenizer_sha256": TOK}
    p = tmp / "bank.json"
    json.dump(raw, open(p, "w"))
    return g.Bank(p)


def _capture(tmp, b, status="synthetic", real=False):
    """A well-formed capture for the tiny bank; real=True adds the fields only a real capture has."""
    d = tmp / "cap"; d.mkdir()
    npos = sum(c["n_tokens"] for c in b.cells)
    rng = np.random.default_rng(0)
    sha, first, lines = {}, 0, []
    for name in g.ROW_FILES:
        rows = rng.standard_normal((npos, 2, 4)).astype("<f4")
        rows.tofile(d / name); sha[name] = _sha(rows.tobytes())
    for c in b.cells:
        r = {"id": c["id"], "n": c["n_tokens"], "token_ids": c["token_ids"], "first_position": first}
        if real:
            r["steps_differing_with_capture"] = 0
        lines.append(json.dumps(r)); first += c["n_tokens"]
    (d / "index.jsonl").write_text("\n".join(lines) + "\n")
    sha["index.jsonl"] = _sha((d / "index.jsonl").read_bytes())
    man = {"schema": g.MANIFEST_SCHEMA, "status": "complete" if real else status, "cells": len(b.cells), "positions": npos, "layers": 2, "hidden": 4,
           "layout": g.LAYOUT, "sha256": sha, "bank_sha256": b.sha256, "tokenizer_sha256": "sha256:" + TOK}
    if real:
        size = npos * 2 * 4 * 4
        man.update(steps_differing_with_capture=0, bytes={n: size for n in g.ROW_FILES}, expected_bytes={n: size for n in g.ROW_FILES})
    json.dump(man, open(d / "manifest.json", "w"))
    return d


def _man(d, **kw):
    m = json.load(open(d / "manifest.json")); m.update(kw); json.dump(m, open(d / "manifest.json", "w"))


def _rows(d, name, fn, rehash=True):
    a = np.fromfile(d / name, dtype="<f4").reshape(-1, 2, 4).copy()
    a = fn(a); a.astype("<f4").tofile(d / name)
    if rehash:
        m = json.load(open(d / "manifest.json")); m["sha256"][name] = _sha((d / name).read_bytes()); json.dump(m, open(d / "manifest.json", "w"))


def _index(d, fn, rehash=True):
    rows = [json.loads(l) for l in (d / "index.jsonl").read_text().splitlines()]
    out = fn(rows)
    (d / "index.jsonl").write_text(out if isinstance(out, str) else "\n".join(json.dumps(r) for r in out) + "\n")
    if rehash:
        m = json.load(open(d / "manifest.json")); m["sha256"]["index.jsonl"] = _sha((d / "index.jsonl").read_bytes()); json.dump(m, open(d / "manifest.json", "w"))


def _setm(d, path, value):
    m = json.load(open(d / "manifest.json")); x = m
    for k in path[:-1]:
        x = x[k]
    x[path[-1]] = value; json.dump(m, open(d / "manifest.json", "w"))


def _delm(d, key):
    m = json.load(open(d / "manifest.json")); del m[key]; json.dump(m, open(d / "manifest.json", "w"))


def _swap(rows):
    rows = [rows[1], rows[0]]; first = 0
    for r in rows:
        r["first_position"] = first; first += r["n"]
    return rows


def _nan(a):
    a[1, 0, 0] = np.nan; return a


def _inf(a):
    a[4, 1, 3] = np.inf; return a


def _zero_row(a):
    a[1] = 0; return a


CORRUPTIONS = {
    # shape and completeness
    "manifest declares 4 layers x 2 hidden for the same bytes": lambda d: _man(d, layers=4, hidden=2),
    "manifest declares 1 layer x 8 hidden for the same bytes": lambda d: _man(d, layers=1, hidden=8),
    "one layer missing, self-consistent": lambda d: (_rows(d, "ffn_in.f32", lambda a: a[:, :1]), _rows(d, "resid.f32", lambda a: a[:, :1]), _man(d, layers=1)),
    "layers given as a list": lambda d: _man(d, layers=[0, 1]),
    "layers given as true": lambda d: _man(d, layers=True),
    "manifest lacks bank_sha256": lambda d: _delm(d, "bank_sha256"),
    "manifest lacks tokenizer_sha256": lambda d: _delm(d, "tokenizer_sha256"),
    "manifest lacks schema": lambda d: _delm(d, "schema"),
    "manifest lacks sha256": lambda d: _delm(d, "sha256"),
    "manifest lacks the index hash": lambda d: _setm(d, ["sha256"], {k: v for k, v in json.load(open(d / "manifest.json"))["sha256"].items() if k != "index.jsonl"}),
    "manifest is a list": lambda d: (d / "manifest.json").write_text("[]"),
    "manifest is not JSON": lambda d: (d / "manifest.json").write_text("{"),
    "manifest is missing": lambda d: (d / "manifest.json").unlink(),
    "wrong schema": lambda d: _man(d, schema="other"),
    "wrong layout": lambda d: _man(d, layout="layer-major"),
    "status fault": lambda d: _man(d, status="fault"),
    "manifest cells count wrong": lambda d: _man(d, cells=5),
    "manifest positions wrong": lambda d: _man(d, positions=6),
    # identity
    "bank hash wrong": lambda d: _man(d, bank_sha256="sha256:" + "0" * 64),
    "tokenizer hash wrong": lambda d: _man(d, tokenizer_sha256="sha256:" + "0" * 64),
    "index hash wrong": lambda d: _setm(d, ["sha256", "index.jsonl"], "sha256:" + "0" * 64),
    "row hash wrong": lambda d: _setm(d, ["sha256", "ffn_in.f32"], "sha256:" + "0" * 64),
    "residual rows are a copy of the FFN-input rows": lambda d: (shutil.copy(d / "ffn_in.f32", d / "resid.f32"), _setm(d, ["sha256", "resid.f32"], json.load(open(d / "manifest.json"))["sha256"]["ffn_in.f32"])),
    # values
    "NaN in a row, rehashed": lambda d: _rows(d, "ffn_in.f32", _nan),
    "infinity in a row, rehashed": lambda d: _rows(d, "ffn_in.f32", _inf),
    "a read row entirely zero, rehashed": lambda d: _rows(d, "ffn_in.f32", _zero_row),
    "file entirely zero, rehashed": lambda d: _rows(d, "ffn_in.f32", lambda a: a * 0),
    "one value changed, not rehashed": lambda d: _rows(d, "ffn_in.f32", lambda a: a + 1, rehash=False),
    "truncated, rehashed": lambda d: _rows(d, "ffn_in.f32", lambda a: a[:-1]),
    "truncated, not rehashed": lambda d: _rows(d, "ffn_in.f32", lambda a: a[:-1], rehash=False),
    "row file missing": lambda d: (d / "ffn_in.f32").unlink(),
    # index
    "two index lines swapped and renumbered": lambda d: _index(d, _swap),
    "index reversed without renumbering": lambda d: _index(d, lambda r: r[::-1]),
    "index line dropped": lambda d: _index(d, lambda r: r[:1]),
    "index line duplicated": lambda d: _index(d, lambda r: r + r[-1:]),
    "index id renamed": lambda d: _index(d, lambda r: [dict(r[0], id="zz"), r[1]]),
    "token id changed": lambda d: _index(d, lambda r: [dict(r[0], token_ids=[1, 2, 9]), r[1]]),
    "n differs from the token count": lambda d: _index(d, lambda r: [dict(r[0], n=2), r[1]]),
    "first_position shifted": lambda d: _index(d, lambda r: [r[0], dict(r[1], first_position=4)]),
    "index line without token_ids": lambda d: _index(d, lambda r: [{k: v for k, v in r[0].items() if k != "token_ids"}, r[1]]),
    "index line is a list": lambda d: _index(d, lambda r: "[]\n" + json.dumps(r[1]) + "\n"),
    "trailing blank line in the index": lambda d: _index(d, lambda r: "\n".join(json.dumps(x) for x in r) + "\n\n"),
    "index not newline-terminated": lambda d: _index(d, lambda r: "\n".join(json.dumps(x) for x in r)),
    "index not JSON": lambda d: _index(d, lambda r: "{\n"),
    "index hash stale after an edit": lambda d: _index(d, _swap, rehash=False),
}


def _refusal(fn):
    """'refused' for a SystemExit that starts REFUSED:, 'accepted' for a return, else the exception's name."""
    try:
        fn()
    except SystemExit as e:
        return "refused" if str(e).startswith("REFUSED:") else "exit without REFUSED"
    except Exception as e:
        return type(e).__name__
    return "accepted"


def test_reader_accepts_a_well_formed_capture(tmp_path):
    b = _bank(tmp_path); d = _capture(tmp_path, b)
    for name in g.ROW_FILES:
        rows, L, H = g.load_rows(d, b, name, synthetic=True, pins=PINS)
        assert (L, H) == (2, 4) and rows[("ev", "final")].shape == (1, 2, 4)


@pytest.mark.parametrize("name", sorted(CORRUPTIONS))
def test_reader_refuses_every_corruption(tmp_path, name):
    b = _bank(tmp_path); d = _capture(tmp_path, b)
    CORRUPTIONS[name](d)
    assert _refusal(lambda: g.load_rows(d, b, "ffn_in.f32", synthetic=True, pins=PINS)) == "refused", name


def test_reader_checks_shape_against_the_pins_not_the_manifest(tmp_path):
    b = _bank(tmp_path); d = _capture(tmp_path, b)
    assert _refusal(lambda: g.load_rows(d, b, "ffn_in.f32", synthetic=True)) == "refused"          # SYNTH_PINS: 4 x 96
    assert _refusal(lambda: g.load_rows(d, b, "ffn_in.f32", synthetic=True, pins={"layers": 2, "hidden": 8, "bank_sha256": None})) == "refused"
    assert g.REAL_PINS["layers"] == 34 and g.REAL_PINS["hidden"] == 2560 and g.REAL_PINS["bank_sha256"].startswith("sha256:")


def test_reader_synthetic_flag_and_real_only_fields(tmp_path):
    b = _bank(tmp_path)
    (tmp_path / "s").mkdir(); (tmp_path / "r").mkdir()
    ds, dr = _capture(tmp_path / "s", b), _capture(tmp_path / "r", b, real=True)
    assert _refusal(lambda: g.load_rows(ds, b, "ffn_in.f32", synthetic=False, pins=PINS)) == "refused"      # synthetic without the flag
    assert _refusal(lambda: g.load_rows(dr, b, "ffn_in.f32", synthetic=True, pins=PINS)) == "refused"       # real under the flag
    assert _refusal(lambda: g.load_rows(dr, b, "ffn_in.f32", synthetic=False, pins=PINS)) == "accepted"
    pinned = dict(PINS, bank_sha256="sha256:" + "0" * 64)
    assert _refusal(lambda: g.load_rows(dr, b, "ffn_in.f32", synthetic=False, pins=pinned)) == "refused"    # not the pinned bank
    for change in (lambda: _man(dr, steps_differing_with_capture=7), lambda: _delm(dr, "bytes"),
                   lambda: _man(dr, steps_differing_with_capture=False), lambda: _man(dr, steps_differing_with_capture=0.0),
                   lambda: _index(dr, lambda r: [dict(r[0], steps_differing_with_capture=False), r[1]]),
                   lambda: _setm(dr, ["expected_bytes", "ffn_in.f32"], 8),
                   lambda: _index(dr, lambda r: [dict(r[0], steps_differing_with_capture=1), r[1]]),
                   lambda: _index(dr, lambda r: [{k: v for k, v in r[0].items() if k != "steps_differing_with_capture"}, r[1]])):
        d2 = tmp_path / f"r{len(list(tmp_path.iterdir()))}"; shutil.copytree(dr, d2)
        keep, globals()["_dr"] = dr, d2
        dr = d2; change(); bad = d2; dr = keep
        assert _refusal(lambda: g.load_rows(bad, b, "ffn_in.f32", synthetic=False, pins=PINS)) == "refused"


def test_reader_refuses_bank_positions_outside_the_prompt(tmp_path):
    b = _bank(tmp_path)
    cells = copy.deepcopy(b.cells); cells[0]["final_position"] = 3            # the prompt has 3 tokens: 0..2
    (tmp_path / "x").mkdir()
    b2 = _bank(tmp_path / "x", cells); d = _capture(tmp_path / "x", b2)
    assert _refusal(lambda: g.load_rows(d, b2, "ffn_in.f32", synthetic=True, pins=PINS)) == "refused"


def test_answers_file_must_cover_every_evaluated_prompt(tmp_path):
    b = _bank(tmp_path)
    g.check_answers(b, {"c0": "match"})
    for bad in ({}, {"c0": "match", "c1": "match"}, {"c0": "yes"}, {"c0": None}, []):
        assert _refusal(lambda: g.check_answers(b, bad)) == "refused"


def test_caveats_are_generated():
    rates = {"hidden": 96, "noise_sd": 0.15, "power": {"pair_component": {"0.3": {"flags": 100, "seeds": 100}, "smallest_amplitude_at_80_percent": 0.3},
                                                       "object_component": {"0.15": {"flags": 17, "seeds": 100}}}}
    null = {"statistic": 0.0, "pair_effect": False, "null_relation_permutation": {"method": "enumerated", "arrangements_used": 120}}
    c = g.caveats_for(null, False, rates)
    assert g.CAVEAT_ABSENCE in c and g.CAVEAT_POWER in c and g.CAVEAT_SECONDARY not in c
    assert any("120 arrangements" in x and "1/120 = 0.0083" in x for x in c)
    assert any("100 of 100 runs at relative amplitude 0.3" in x for x in c) and any("17 of 100 runs at relative amplitude 0.15" in x for x in c)
    pos = dict(null, pair_effect=True)
    c2 = g.caveats_for(pos, True, None)
    assert g.CAVEAT_ABSENCE not in c2 and g.CAVEAT_SECONDARY in c2 and g.CAVEAT_POWER in c2
    text = " ".join(c + c2).lower()
    assert "no component" not in text and "at or above" not in text


def test_layer_selection_cannot_see_heldout_entities(tmp_path):
    """Replacing every row of every held-out entity (admission and evaluated, both positions) with noise
    leaves every layer-selection score, and so every selected layer, exactly unchanged."""
    import synth_capture
    here = pathlib.Path(g.__file__).parent
    bank_p = here / "gq3_bank.json"
    raw = json.load(open(bank_p))
    synth_capture.build(raw, "E", tmp_path / "case-E", bank_path=bank_p)
    b = g.Bank(bank_p)
    rows, L, H = g.load_rows(tmp_path / "case-E", b, "ffn_in.f32", synthetic=True)
    held_ev, held_ad = np.isin(b.e_ent, b.held_ents), np.isin(b.a_ent, b.held_ents)
    assert held_ev.sum() and held_ad.sum()
    other = {k: v.copy() for k, v in rows.items()}
    rng = np.random.default_rng(1)
    for pos in ("subject", "final"):
        other[("ev", pos)][held_ev] = rng.standard_normal(other[("ev", pos)][held_ev].shape) * 5
        other[("ad", pos)][held_ad] = rng.standard_normal(other[("ad", pos)][held_ad].shape) * 5
    for cls, pos, what in (("final", "final", "relation"), ("subject_non_initial", "subject", "entity"), ("final", "final", "entity")):
        a = g.loo_layer_scores(b, rows[("ev", pos)], rows[("ad", pos)], cls, what)
        c = g.loo_layer_scores(b, other[("ev", pos)], other[("ad", pos)], cls, what)
        assert np.array_equal(a, c), (cls, what)


def test_command_line_refuses_without_a_traceback(tmp_path):
    import subprocess, sys
    here = pathlib.Path(g.__file__).parent
    (tmp_path / "nomanifest").mkdir(); (tmp_path / "afile").write_text("x"); (tmp_path / "bad.json").write_text("{")
    run = lambda *a: subprocess.run([sys.executable, str(here / "gq3_analysis.py"), str(here / "gq3_bank.json"), *a], capture_output=True, text=True)
    out = tmp_path / "out.json"
    for args in ([str(tmp_path / "nomanifest"), str(out)], [str(tmp_path / "missing"), str(out)], [str(tmp_path / "afile"), str(out)],
                 [str(tmp_path / "nomanifest"), str(tmp_path / "out.txt")],
                 [str(tmp_path / "nomanifest"), str(out), "--rates", str(tmp_path / "bad.json")],
                 [str(tmp_path / "nomanifest"), str(out), "--answers", str(tmp_path / "missing.json")]):
        r = run(*args)
        assert r.returncode != 0 and r.stderr.startswith("REFUSED:") and "Traceback" not in r.stderr, args
        assert not out.exists() and r.stdout == ""
