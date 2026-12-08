"""GW-TEMPLATE-FACTORIAL test 2: independent semantic audit of the plan.

MODEL-FREE. It shares no code with the plan builder or the feasibility
script. From the admitted baseline plan and the test 1 population proposal
it re-derives:

- the development population;
- the donor rule;
- each map's positions.

It then checks every arm of a test 2 plan for the semantics the runner
cannot see. The runner checks only geometry and token IDs.

**Per target cell:**

- the target run is (r, p, Y), p in {P2, P3}, Y in the development
  population;
- the cell has the exact 21-arm name set;
- the declared donors are the rule's donors (same subject length, the four
  answer sets disjoint in P2 and P3, salted-hash order, first two).

**Per arm:**

- **donor relation and entity** match the arm class:
  - S: (r', p, Y);
  - D_k: (r', p, X_k);
  - E_k: (r, p, X_k);
  - identity: the target itself;
- **the window target span** covers every relation-bearing position of the
  target, and the window source span every relation-bearing position of the
  donor. Relation-bearing means after the subject, before the readout, and
  not the template's "," or " the";
- **the word map** is exactly the relation word: " capital" or " code";
- **the readout** is never in a span, and spans end one position before it;
- the declared span token IDs are the runs' tokens at those positions;
- the start layer is the arm's (1 or 16; identity 16), and the mode is
  `replace`;
- no run belongs to the holdout, to P1 or to a subject-echo country.

**Totals:** 236 cells and 4,956 arms. The union candidate set contains every
answer class's accepted tokens.

`audit(plan)` returns a list of failures; empty means the plan passes.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "output/gw-template-factorial/baseline-01/plan.json"
POP = ROOT / "output/gw-template-factorial/test1-population-01.json"
RELS = ("capital", "currency_code_iso4217")
PHR = ("P2", "P3")
SALT = "gw-template-factorial/test2-donors/v1|"
FUNCTION_TOKENS = {236764, 506}  # "," and " the"
RELATION_WORD = {"capital": 5279, "currency_code_iso4217": 3393}
LAYER_OF = {"L1": 1, "L16": 16}
EXPECT_CELLS = 236
EXPECT_ARMS = 4956


def _names() -> list[str]:
    out = ["identity"]
    for a in ("L1", "L16"):
        for m in ("window", "word"):
            out += [f"S-{m}-{a}", f"D1-{m}-{a}", f"D2-{m}-{a}", f"E1-{m}-{a}", f"E2-{m}-{a}"]
    return out


NAMES = _names()


class Ref:
    """Independent re-derivation from the baseline and the population."""

    def __init__(self):
        b = json.loads(BASE.read_text())
        pop = json.loads(POP.read_text())
        self.cells = {c["id"]: c for c in b["cells"]}
        self.cands = b["candidate_sets"]
        self.holdout = set(pop["proposed_test3_entity_holdout"]["countries"])
        self.echo = set(pop["subject_echo"]["capital"]) | set(pop["subject_echo"]["currency_code_iso4217"])
        self.dev = sorted(set(pop["populations"]["joint_countries"]) - self.holdout - self.echo)
        self.donors = {y: self._donors(y) for y in self.dev}

    def cell(self, r, p, c):
        return self.cells[f"{r}|{p}|{c}"]

    def acc(self, r, p, c):
        return set(self.cell(r, p, c)["accepted_first_tokens"])

    def _donors(self, y):
        n = len(self.cell("capital", "P2", y)["subject"]["tokens"])
        ok = []
        for x in self.dev:
            if x == y or len(self.cell("capital", "P2", x)["subject"]["tokens"]) != n:
                continue
            if all(not (s & t) for p in PHR
                   for i, s in enumerate([self.acc(r, p, z) for z in (y, x) for r in RELS])
                   for j, t in enumerate([self.acc(r, p, z) for z in (y, x) for r in RELS]) if i < j):
                ok.append(x)
        ok.sort(key=lambda x: hashlib.sha256((SALT + y + "|" + x).encode()).hexdigest())
        return ok[:2]

    def relation_bearing(self, cid):
        c = self.cells[cid]
        end = c["subject"]["tokens"][-1]
        return [i for i in range(end + 1, c["readout"]) if c["token_ids"][i] not in FUNCTION_TOKENS]


def audit(plan: dict, ref: Ref | None = None) -> list[str]:
    ref = ref or Ref()
    other = {RELS[0]: RELS[1], RELS[1]: RELS[0]}
    f = []
    runs = plan["runs"]
    for rid in runs:
        r, p, c = rid.split("|")
        if c in ref.holdout:
            f.append(f"run {rid}: holdout country")
        if p not in PHR:
            f.append(f"run {rid}: phrasing {p} is out of scope")
        if c in ref.echo:
            f.append(f"run {rid}: subject-echo country")
        if c not in ref.dev:
            f.append(f"run {rid}: not a development country")
        cc = ref.cells.get(rid)
        if cc is None or runs[rid]["tokens"] != cc["token_ids"]:
            f.append(f"run {rid}: tokens differ from the baseline")
    union = set(next(iter(plan["candidate_sets"].values()))) if len(plan["candidate_sets"]) == 1 else set()
    if len(plan["candidate_sets"]) != 1:
        f.append("expected exactly one (union) candidate set")
    seen = set()
    for t in plan["targets"]:
        r, p, y = t["run"].split("|")
        tid = t["id"]
        if tid != f"t2|{t['run']}" or tid in seen:
            f.append(f"{tid}: id malformed or repeated")
        seen.add(tid)
        if r not in RELS or p not in PHR or y not in ref.dev:
            f.append(f"{tid}: target outside the design")
            continue
        if (t.get("relation"), t.get("other_relation"), t.get("phrasing"), t.get("country")) != (r, other[r], p, y):
            f.append(f"{tid}: target metadata disagrees with its run")
        if t.get("donors") != ref.donors[y]:
            f.append(f"{tid}: donors {t.get('donors')} are not the rule's {ref.donors[y]}")
        x = ref.donors[y]
        for z in (y, *x):
            for rr in RELS:
                if not ref.acc(rr, p, z) <= union:
                    f.append(f"{tid}: union candidates miss {rr} answers of {z}")
        names = [a["name"] for a in t["arms"]]
        if names != NAMES:
            f.append(f"{tid}: arm names differ from the design")
        tc = ref.cells[t["run"]]
        t_bearing = ref.relation_bearing(t["run"])
        for a in t["arms"]:
            w = f"{tid} {a['name']}"
            name = a["name"]
            if name == "identity":
                want_donor, m, layer = t["run"], "window", 16
                if not a.get("identity"):
                    f.append(f"{w}: identity not declared")
            else:
                parts = name.split("-")
                if len(parts) != 3 or parts[2] not in LAYER_OF or parts[1] not in ("window", "word"):
                    f.append(f"{w}: unparseable arm name")
                    continue
                kind, m, layer = parts[0], parts[1], LAYER_OF[parts[2]]
                if kind == "S":
                    want_donor = f"{other[r]}|{p}|{y}"
                elif kind in ("D1", "D2"):
                    want_donor = f"{other[r]}|{p}|{x[int(kind[1]) - 1]}"
                elif kind in ("E1", "E2"):
                    want_donor = f"{r}|{p}|{x[int(kind[1]) - 1]}"
                else:
                    f.append(f"{w}: unknown arm class")
                    continue
                if a.get("identity"):
                    f.append(f"{w}: identity declared on a non-identity arm")
            if a["donor_run"] != want_donor:
                f.append(f"{w}: donor run {a['donor_run']} is not {want_donor} (wrong donor relation or entity)")
                continue
            if a["from_layer"] != layer:
                f.append(f"{w}: start layer {a['from_layer']} is not {layer}")
            if a.get("mode") != "replace":
                f.append(f"{w}: mode is not replace")
            dc = ref.cells[want_donor]
            src, tgt = a["source_span"], a["target_span"]
            if tc["readout"] in tgt or dc["readout"] in src:
                f.append(f"{w}: a span includes the readout")
            if len(src) != len(tgt) or src != list(range(src[0], src[0] + len(src))) or \
                    tgt != list(range(tgt[0], tgt[0] + len(tgt))):
                f.append(f"{w}: spans unequal or not contiguous")
            if a["source_span_ids"] != [dc["token_ids"][i] for i in src if i < len(dc["token_ids"])] or \
                    a["target_span_ids"] != [tc["token_ids"][i] for i in tgt if i < len(tc["token_ids"])]:
                f.append(f"{w}: declared span ids are not the runs' tokens")
            if m == "window":
                if tgt[-1] != tc["readout"] - 1 or src[-1] != dc["readout"] - 1:
                    f.append(f"{w}: window does not end one position before the readout")
                if not set(t_bearing) <= set(tgt):
                    f.append(f"{w}: target window misses relation-bearing positions {sorted(set(t_bearing) - set(tgt))}")
                d_bearing = ref.relation_bearing(want_donor)
                if not set(d_bearing) <= set(src):
                    f.append(f"{w}: source window misses relation-bearing positions {sorted(set(d_bearing) - set(src))}")
                if any(i <= tc["subject"]["tokens"][-1] for i in tgt) or any(i <= dc["subject"]["tokens"][-1] for i in src):
                    f.append(f"{w}: window reaches into the subject")
            else:
                dr = want_donor.split("|")[0]
                if [tc["token_ids"][i] for i in tgt] != [RELATION_WORD[r]] or \
                        [dc["token_ids"][i] for i in src] != [RELATION_WORD[dr]]:
                    f.append(f"{w}: word map is not exactly the relation word")
    n_arms = sum(len(t["arms"]) for t in plan["targets"])
    if len(plan["targets"]) != EXPECT_CELLS or n_arms != EXPECT_ARMS:
        f.append(f"accounting: {len(plan['targets'])} cells / {n_arms} arms, expected {EXPECT_CELLS} / {EXPECT_ARMS}")
    want_cells = {f"t2|{r}|{p}|{y}" for y in ref.dev for r in RELS for p in PHR}
    if seen != want_cells:
        f.append(f"accounting: target set differs from the design ({len(seen ^ want_cells)} differences)")
    return f


def main(argv):
    if len(argv) != 1:
        print("usage: gwtemplate_test2_audit.py PLAN_JSON", file=sys.stderr)
        return 2
    fails = audit(json.loads(Path(argv[0]).read_text()))
    print(json.dumps({"result": "PASSED" if not fails else "FAILED", "failures": fails[:50], "n": len(fails)}, indent=1))
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
