"""GW-TEMPLATE-FACTORIAL test 2: what are the "other" outcomes? (post hoc, model-free)

Written AFTER test 2 was executed and reported (test2-02, report sha 36636da9).
It is exploratory and descriptive, and it does not change the test 2 result or
its bound analysis. It reads the admitted runner records and the baseline plan,
and runs no model.

For every non-identity arm whose greedy token falls outside the four test 2
classes (r(Y), r'(Y), r(X'), r'(X')), it decodes the token with the pinned
tokenizer and assigns the first matching category, in this order:

- **other_country_r'**: an accepted first token of some country's answer
  under the other relation r'. The right relation but neither Y nor X',
  i.e. a different entity.
- **other_country_r**: some country's answer under the original relation r.
- **code_like**: 2-4 uppercase ASCII letters (a currency-code shape not in
  any accepted set).
- **function_or_punct**: a stripped token that is empty, punctuation only, or
  in a short list of function words.
- **word**: anything else.

The categories are checked over all 246 baseline countries in the arm's
phrasing, not only the 59 development countries. It also reports, for
"other" arms, whether r'(Y) is ranked in the top 5 and the arm's top decoded
tokens.

    gwtemplate_test2_other_tokens.py OUT_DIR OUT_JSON
"""
from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import gwtemplate_baseline_plan as bp  # noqa: E402
import gwtemplate_test2_analyze as analysis  # noqa: E402

FUNCTION = {"the", "a", "an", "of", "in", "is", "and", "to", "for", "it", "its", "this", "that", "known",
            "called", "officially", "not", "also", "currently", "located", "named", "which", "one", "",
            "city", "capital", "code", "currency", "iso"}
CODE = re.compile(r"^[A-Z]{2,4}$")
TOP_SHOWN = 25


def category(tok: str, tid: int, any_rp: set, any_r: set) -> str:
    if tid in any_rp:
        return "other_country_r'"
    if tid in any_r:
        return "other_country_r"
    s = tok.strip()
    if CODE.match(s):
        return "code_like"
    if not s or not any(ch.isalnum() for ch in s) or s.lower() in FUNCTION:
        return "function_or_punct"
    return "word"


def main(argv):
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    out_dir, out_json = Path(argv[0]), Path(argv[1])
    tok = bp.tokenizer()
    plan = json.loads((out_dir / "plan.json").read_text())
    rows = [json.loads(line) for line in (out_dir / "run/runner-out.jsonl").read_text().splitlines()]
    bplan = json.loads((ROOT / "output/gw-template-factorial/baseline-01/plan.json").read_text())
    arms = analysis.per_arm(plan, rows, bplan)
    acc = collections.defaultdict(set)  # (relation, phrasing) -> union of accepted first tokens
    accd = {}
    for c in bplan["cells"]:
        acc[(c["relation_name"], c["phrasing"])] |= set(c["accepted_first_tokens"])
        accd[c["id"]] = set(c["accepted_first_tokens"])
    dec = lambda i: tok.decode([i])  # noqa: E731
    i = 0
    groups = collections.defaultdict(lambda: {"n": 0, "other": 0, "cat": collections.Counter(),
                                              "tokens": collections.Counter(), "rpY_top5": 0})
    for t, row in zip(plan["targets"], rows):
        for a in t["arms"]:
            if a["name"] == "identity":
                continue
            rec = arms[i]
            i += 1
            p = analysis.parse(a["name"])
            assert (rec["kind"], rec["map"], rec["layer"]) == (p[0], p[2], p[3]) and rec["target"] == t["country"]
            g = groups[(rec["relation"], rec["phrasing"], rec["map"], f"L{rec['layer']}", rec["kind"])]
            g["n"] += 1
            if rec["outcome"] != "other":
                continue
            ro = row["arms"][a["name"]]["readout"]
            nid = ro["next"]
            s = dec(nid)
            g["other"] += 1
            g["cat"][category(s, nid, acc[(t["other_relation"], t["phrasing"])],
                              acc[(t["relation"], t["phrasing"])])] += 1
            g["tokens"][s] += 1
            rpy = accd[f"{t['other_relation']}|{t['phrasing']}|{t['country']}"]
            if rpy & set(ro["top_k_ids"][:5]):
                g["rpY_top5"] += 1
    assert i == len(arms)
    rep = {"schema": "larql.gwtemplate.test2-other-tokens.v1",
           "status": "post hoc, descriptive, model-free; does not alter the test 2 result",
           "source_output_sha256": analysis_sha(out_dir / "run/runner-out.jsonl"),
           "groups": {"|".join(k): {"n": v["n"], "other": v["other"], "categories": dict(v["cat"]),
                                    "rpY_in_top5_among_other": v["rpY_top5"],
                                    "top_tokens": v["tokens"].most_common(TOP_SHOWN)}
                      for k, v in sorted(groups.items())}}
    out_json.write_text(json.dumps(rep, indent=1, ensure_ascii=False) + "\n")
    return 0


def analysis_sha(p: Path) -> str:
    import hashlib
    return "sha256:" + hashlib.sha256(p.read_bytes()).hexdigest()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
