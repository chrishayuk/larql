"""EXT-FFN-1 D22: summarise the screen and apply the pre-fixed selection rule. No model.

Usage: d22_select.py            (writes selection.json and screen_summary.json; refuses to overwrite)
"""
import json, os, statistics as st, collections
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.expanduser("~/chris-models/ext-ffn-1-qual/d22")
FLOOR = 0.20


def rate(outcomes, what="match"):
    return sum(o == what for o in outcomes) / len(outcomes) if outcomes else float("nan")


def summarise(raw):
    facts = {f["index"]: f for f in raw["facts"]}
    cells = collections.defaultdict(list)
    for r in raw["results"]:
        cells[(r["layer"], r["objective"], r["level"])].append(r)
    table = {}
    for (layer, obj, level), rs in sorted(cells.items()):
        gain = [rate(r["eval"]["outcome"]) - rate(facts[r["fact"]]["empty"]["eval"]["outcome"]) for r in rs]
        table[f"L{layer}/{obj}/m{int(level)}"] = {
            "layer": layer, "objective": obj, "level": level, "facts": len(rs),
            "converged": sum(r["converged"] for r in rs), "installed": sum(r["installed"] for r in rs),
            "steps_median": st.median(r["steps"] for r in rs),
            "gain_per_fact": gain, "gain": st.mean(gain),
            "recall": st.mean(rate(r["eval"]["outcome"]) for r in rs),
            "unresolved": st.mean(rate(r["eval"]["outcome"], "unresolved") for r in rs),
            "first_token_recall": st.mean(sum(r["eval"]["first"]) / len(r["eval"]["first"]) for r in rs),
            "first_token_only": sum(a and o != "match" for r in rs for a, o in zip(r["eval"]["first"], r["eval"]["outcome"])),
            "train_recall": st.mean(rate(r["train"]["outcome"]) for r in rs),
            "spec_a_match": st.mean(rate(r["spec_a"]["outcome"]) for r in rs),
            "spec_a_unresolved": st.mean(rate(r["spec_a"]["outcome"], "unresolved") for r in rs),
            "spec_b_match": st.mean(rate(r["spec_b"]["outcome"]) for r in rs),
            "spec_b_unresolved": st.mean(rate(r["spec_b"]["outcome"], "unresolved") for r in rs),
            "v_norm_rel_median": st.median(r["v_norm_rel"] for r in rs),
            "max_gap_error_median": st.median(r["max_abs_gap_error"] for r in rs),
        }
    return table


if __name__ == "__main__":
    raw = json.load(open(os.path.join(OUT, "screen_raw.json")))
    table = summarise(raw)
    configs = sorted({(c["layer"], c["objective"]) for c in table.values()})
    score = {cfg: sum(table[f"L{cfg[0]}/{cfg[1]}/m{m}"]["gain"] for m in (1, 3, 5)) / 3 for cfg in configs}
    best = sorted(configs, key=lambda c: (-round(score[c], 9), c[1] != "S", c[0]))[0]
    any_floor = any(c["gain"] >= FLOOR for c in table.values())
    sel = {"rule": "highest mean screen gain over the three levels; ties S before M, then lower layer",
           "scores": {f"L{l}/{o}": s for (l, o), s in score.items()}, "selected": list(best),
           "any_cell_at_or_above_floor": any_floor, "run_validation": any_floor,
           "selected_levels_at_or_above_floor": [m for m in (1, 3, 5) if table[f"L{best[0]}/{best[1]}/m{m}"]["gain"] >= FLOOR]}
    for name, obj in (("selection.json", sel), ("screen_summary.json", table)):
        p = os.path.join(HERE, name)
        assert not os.path.exists(p), f"{name} exists; the selection is made once"
        json.dump(obj, open(p, "w"), indent=1)
    print(json.dumps(sel, indent=1))
    print(f"{'cell':12} conv inst steps  gain  unres first f-only train  specA specB  |v|/|f|")
    for k, c in table.items():
        print(f"{k:12} {c['converged']}/{c['facts']}  {c['installed']}/{c['facts']}  {c['steps_median']:5.0f} {c['gain']:5.2f} {c['unresolved']:5.2f} "
              f"{c['first_token_recall']:5.2f} {c['first_token_only']:5d} {c['train_recall']:5.2f}  {c['spec_a_match']:5.2f} {c['spec_b_match']:5.2f}  {c['v_norm_rel_median']:6.2f}")
