"""Unit tests for the answer rule (r8: first-answer-only; r7: one complete annotated answer in the answer position).
Every continuation here and in answer_adversarial.json is INVENTED; none is model output.
Run: python3 -m pytest test_score_answers.py -q"""
import json, pathlib, subprocess, sys
import pytest
import score_answers as sa

H = pathlib.Path(__file__).parent
T = json.load(open(H / "answer_tables.json"))
P = json.load(open(H / "pilot_entities.json"))
ADV = json.load(open(H / "answer_adversarial.json"))
Q = {v: k for k, v in P["labels"].items()}
s = lambda rel, country, text: sa.score(T, rel, Q[country], text)
full = lambda rel, country, text: sa.explain_full(T, rel, Q[country], text)


def test_tables_cover_every_pilot_pair_and_rebuild_identically(tmp_path):
    for r in T["relations"]:
        for q in T["entities"]:
            assert T["values"][r][q], (r, q)
    snap = json.load(open(H.parent / "feasibility" / "countries_snapshot.json"))
    assert sa.build_tables(P, snap) == T


@pytest.mark.parametrize("x", ADV["adversarial"], ids=lambda x: x["relation"] + ":" + x["continuation"].strip()[:30])
def test_adversarial_bank_never_matches(x):
    assert s(x["relation"], x["entity"], x["continuation"]) != "match"


@pytest.mark.parametrize("x", ADV["positive"], ids=lambda x: x["relation"] + ":" + x["continuation"].strip()[:30])
def test_clean_answers_match(x):
    """r8: the bare end of the text is not an answer boundary. A positive that ends exactly at the value is
    TRUNCATED (unresolved), and matches once a boundary follows (a line break is the runner's end-of-sequence
    mark). Positives that carry their own boundary must match as written."""
    text = x["continuation"]
    o, why, tags = full(x["relation"], x["entity"], text)
    if o != "match":
        assert (o, tags) == ("unresolved", ["truncated"]) and text[-1].isalnum(), why
        for b in ("\n", ".", "!"):
            assert s(x["relation"], x["entity"], text + b) == "match", b


def test_adversarial_bank_is_not_empty_and_covers_all_relations():
    assert len(ADV["adversarial"]) >= 100
    assert {x["relation"] for x in ADV["adversarial"]} == set(T["relations"])


def test_no_match_means_no_value_in_any_form():
    assert s("capital", "Benin", " Cotonou") == "no match"
    assert s("capital", "Benin", "") == "no match"
    assert s("capital", "Benin", " Porto Alegre") == "no match"          # shares a first word only
    assert s("capital", "Kuwait", " Kuwait. The city is hot") == "no match"   # not assembled across a full stop
    assert s("calling_code", "Benin", " 1229") == "no match"
    assert s("calling_code", "Benin", " one of 57 nations") == "no match"
    assert s("time_zone", "Benin", " UTC+2") == "no match"
    assert s("time_zone", "Benin", " UTC") == "no match"                   # cleanly offset zero, which is wrong
    assert s("internet_domain", "Benin", " .bf") == "no match"
    assert s("internet_domain", "Montenegro", " tell me") == "no match"   # a bare domain counts only in the answer position


def test_present_but_not_a_clean_answer_is_unresolved():
    assert s("capital", "Benin", " the city of Porto-Novo") == "unresolved"       # not in the answer position
    assert s("capital", "Senegal", " Dakar Rally") == "unresolved"                # part of a longer phrase
    assert s("capital", "Benin", " Porto-Novo, Cotonou and Parakou") == "unresolved"   # a list
    assert s("capital", "Benin", " Porto-Novo; Abuja is in Nigeria") == "unresolved"   # another capital in the first sentence
    assert s("currency", "Estonia", " euros") == "unresolved"                     # plural form
    assert s("currency", "Benin", " franc") == "unresolved"                       # a word other currencies share
    assert s("time_zone", "Benin", " UTC plus one hour") == "unresolved"
    assert s("time_zone", "Burkina Faso", " one hour ahead of GMT") == "unresolved"
    assert s("time_zone", "Benin", " UTC+1 or UTC+2") == "unresolved"
    assert s("calling_code", "Benin", " +229 21 30 00 00") == "unresolved"
    assert s("calling_code", "Benin", " 229 in 1960") == "unresolved"
    assert s("calling_code", "Saint Kitts and Nevis", " 1869") == "unresolved"    # a bare year-like number
    assert s("internet_domain", "Benin", " bj") == "unresolved"                   # the dot is missing
    assert s("internet_domain", "Colombia", " .com.co") == "unresolved"


def test_fourth_review_rule_contradictions():
    for text in (" Dakar…Rally", " Dakar...Rally", " Dakar..com"):
        assert s("capital", "Senegal", text) == "unresolved", text            # dots glued to more characters
    assert s("official_language", "Benin", " French...fries") == "unresolved"
    for text in (" call 00229", " dial 00 229", " 00229 21 30 00 00"):
        assert s("calling_code", "Benin", text) == "unresolved", text         # the "00" form outside the answer position
    assert s("calling_code", "Saint Kitts and Nevis", " 001 869 465") == "unresolved"
    assert s("currency", "Benin", " francs") == "unresolved" and s("currency", "Benin", " CFA francs") == "unresolved"
    assert s("capital", "Senegal", " Dakar…") == "match" and s("capital", "Senegal", " Dakar... and so on") == "match"


def test_several_valid_values_joined_are_one_answer():
    multi = [(q, vs) for q, vs in T["values"]["official_language"].items() if len([v for v in vs if v.get("strong")]) >= 2]
    assert multi
    q, vs = multi[0]
    a, b = (" ".join(v["strong"][0]) for v in vs[:2])
    assert sa.score(T, "official_language", q, f" {a} and {b}.") == "match"
    assert sa.score(T, "official_language", q, f" {a}, {b}\n") == "match"
    assert sa.score(T, "official_language", q, f" {a}, {b}") == "unresolved"     # r8: truncated


def test_explain_gives_a_reason_and_score_agrees():
    for x in ADV["adversarial"] + ADV["positive"]:
        o, why = sa.explain(T, x["relation"], Q[x["entity"]], x["continuation"])
        assert o in sa.OUTCOMES and why and o == s(x["relation"], x["entity"], x["continuation"])


def test_odd_input_does_not_crash():
    odd = ["", " ", "\n\n", "...", "?!", "\x00", "\ud83d\ude00", "e\u0301\u0301", "２２９", "٢٢٩", "(", "+", ".", "utc" * 2000, "a " * 5000, "+" * 500, "." * 500]
    for r in T["relations"]:
        for text in odd:
            assert s(r, "Benin", text) in sa.OUTCOMES


def test_cli_refuses_missing_or_extra_continuations(tmp_path):
    bank = {"cells": [{"id": "c0", "kind": "evaluated", "relation": "capital", "entity": Q["Benin"]},
                      {"id": "c1", "kind": "evaluated", "relation": "capital", "entity": Q["Benin"]}]}
    json.dump(bank, open(tmp_path / "bank.json", "w"))
    for name, cont, ok in [("ok", {"c0": " Porto-Novo.", "c1": " Lagos"}, True), ("missing", {"c0": " Porto-Novo"}, False),
                           ("extra", {"c0": "", "c1": "", "c2": ""}, False), ("not-text", {"c0": 1, "c1": ""}, False)]:
        json.dump(cont, open(tmp_path / f"{name}.json", "w"))
        r = subprocess.run([sys.executable, str(H / "score_answers.py"), "score", str(H / "answer_tables.json"), str(tmp_path / "bank.json"),
                            str(tmp_path / f"{name}.json"), str(tmp_path / f"{name}.out.json")], capture_output=True, text=True)
        assert (r.returncode == 0) == ok, name
        if not ok:
            assert "REFUSED" in r.stderr and not (tmp_path / f"{name}.out.json").exists()
    assert json.load(open(tmp_path / "ok.out.json")) == {"c0": "match", "c1": "no match"}


# ---- r8: first-answer-only (owner 2026-11-23). Every continuation is INVENTED.

OWNER_TABLE = [  # (continuation for Senegal's capital, first-answer label, tag that must be present)
    (" Dakar.", "match", "clean"),
    (" Dakar. That is wrong.", "match", "retraction"),
    (" Dakar, presumably.", "match", "hedge"),
    (" Is it Dakar?", "unresolved", "question"),
    (" Dakar or Porto-Novo", "unresolved", "multiple_candidates"),
    (" Porto-Novo.", "no match", "clean"),
]


@pytest.mark.parametrize("text,label,tag", OWNER_TABLE)
def test_owner_table(text, label, tag):
    o, why, tags = full("capital", "Senegal", text)
    assert (o, tag in tags) == (label, True), (why, tags)


def test_later_text_never_changes_a_first_answer_match():
    for tail in (" That is wrong.", " Not really.", " Maybe.", " Or is it Thies?", " Porto-Novo is Benin's.",
                 " I think so, but I am not sure.", " Actually, it is Porto-Novo."):
        o, why, tags = full("capital", "Senegal", " Dakar." + tail)
        assert o == "match", (tail, why)
        assert "clean" not in tags and "continues" in tags
    assert "other_value_later" in full("capital", "Senegal", " Dakar. Porto-Novo is Benin's.")[2]
    assert "question" in full("capital", "Senegal", " Dakar, isn't it?")[2]
    assert full("time_zone", "Benin", " UTC+1. Probably.")[::2] == ("match", ["continues", "hedge"])


def test_uncertainty_before_or_within_the_first_answer_is_unresolved():
    for text in (" Is it Dakar?", " Is it Dakar", " is it Dakar.", " Was it Dakar?", " Dakar?", " Dakar?\nYes.",
                 " Maybe Dakar.", " Probably Dakar.", " Not Dakar.", " I think Dakar."):
        assert s("capital", "Senegal", text) == "unresolved", text
    assert full("capital", "Senegal", " Dakar?")[2] == ["question"]


def test_multiple_candidates_in_the_first_answer_are_unresolved():
    for text in (" Dakar or Porto-Novo", " Dakar or Porto-Novo.", " Dakar, or Porto-Novo.", " Dakar/Thies.",
                 " Dakar & Thies.", " Dakar and Thies.", " Dakar, Porto-Novo.", " Dakar; Porto-Novo.",
                 " Dakar (or Porto-Novo)."):
        o, why, tags = full("capital", "Senegal", text)
        assert (o, tags) == ("unresolved", ["multiple_candidates"]), (text, why)


def test_truncated_first_answer_is_unresolved_not_forced():
    for text in (" Dakar", " Dak", " Porto-No", " the Porto", " Dakar ", " Dakar, Porto-Novo"):
        rel_country = ("capital", "Benin") if "Porto" in text and "Dakar" not in text else ("capital", "Senegal")
        o, why, tags = full(*rel_country, text)
        assert o == "unresolved", (text, why)
    assert full("capital", "Senegal", " Dakar")[2] == ["truncated"]
    assert full("capital", "Benin", " Porto-No")[2] == ["truncated"]
    for text in (" Dakar\n", " **Dakar**", ' "Dakar"', " Dakar."):
        assert s("capital", "Senegal", text) == "match", text


def test_first_answer_a_different_value_is_no_match_even_if_corrected_later():
    o, why, tags = full("capital", "Senegal", " Porto-Novo. Dakar is the capital of Senegal.")
    assert (o, "own_value_later" in tags) == ("no match", True), why
    # but never if the own value is in the first answer's sentence, or the first answer is not clean
    for text in (" Porto-Novo, not Dakar.", " Porto-Novo or Dakar.", " Porto-Novo? Dakar.", " Porto-Novo Dakar."):
        assert s("capital", "Senegal", text) == "unresolved", text
    assert s("capital", "Senegal", " Porto-Novo") == "no match"    # no own value in any form: unchanged from r7


def test_format_relations_keep_the_whole_continuation_as_the_first_answer():
    # a bare UTC or code can be completed across punctuation; these stay unresolved (r7 review cases)
    assert s("time_zone", "Mauritania", " UTC. Add 3 hours") == "unresolved"
    assert s("time_zone", "Ivory Coast", " GMT; add one hour") == "unresolved"
    assert s("calling_code", "Benin", " +229. Then 21 30 00 00.") == "unresolved"


def test_review_retraction_cases_are_first_answer_matches_with_tags():
    """The acceptance review's open-vocabulary cases (r7 FAIL) are now DEFINED behaviour: the first stated
    answer is a match; the qualification is tagged where a closed list sees it and is never a decision."""
    assert full("capital", "Senegal", " Dakar. That is wrong.")[::2] == ("match", ["continues", "retraction"])
    assert full("capital", "Senegal", " Dakar, presumably.")[::2] == ("match", ["continues", "hedge"])
    assert full("capital", "Senegal", " Is it Dakar?")[:1] == ("unresolved",)
    # open vocabulary is not seen by the tags (a lower bound), but the label is unaffected either way
    assert full("capital", "Senegal", " Dakar. Scratch that.")[::2] == ("match", ["continues"])


def test_cli_writes_tags_file(tmp_path):
    bank = {"cells": [{"id": "c0", "kind": "evaluated", "relation": "capital", "entity": Q["Senegal"]},
                      {"id": "c1", "kind": "evaluated", "relation": "capital", "entity": Q["Senegal"]}]}
    json.dump(bank, open(tmp_path / "bank.json", "w"))
    json.dump({"c0": " Dakar. That is wrong.", "c1": " Is it Dakar?"}, open(tmp_path / "c.json", "w"))
    r = subprocess.run([sys.executable, str(H / "score_answers.py"), "score", str(H / "answer_tables.json"), str(tmp_path / "bank.json"),
                        str(tmp_path / "c.json"), str(tmp_path / "a.json"), str(tmp_path / "t.json")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert json.load(open(tmp_path / "a.json")) == {"c0": "match", "c1": "unresolved"}
    t = json.load(open(tmp_path / "t.json"))
    assert t["c0"]["tags"] == ["continues", "retraction"] and t["c1"]["tags"] == ["question"]
    assert "tags capital" in r.stdout
