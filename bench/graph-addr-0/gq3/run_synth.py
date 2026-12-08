"""GRAPH-ADDR-0 GQ3: run the analysis on every synthetic case and check SYNTH-expectations.md (r4 cases and
the round-2 single-run items R3 and R4; the many-seed gates R1 and R2 are in run_synth_rates.py).
The checks below restate that file; they must not be edited to obtain a pass.
Usage: run_synth.py BANK.json WORK_DIR OUT.json"""
import json, pathlib, shutil, sys
import synth_capture, gq3_analysis

bank_p, work, out_p = sys.argv[1], pathlib.Path(sys.argv[2]), sys.argv[3]
bank = json.load(open(bank_p))
if work.exists():
    shutil.rmtree(work)
work.mkdir(parents=True)
UNRES = "unresolved (object vs pair cannot be separated)"
NA = "not applicable: no pair effect noted"
SEC = "secondary, not a finding"
INFORMATION_ONLY = {"S"}                    # its gate is the false-positive rate (R1)
res = {}
for case in synth_capture.CASES:
    cb = synth_capture.bank_for(bank, case)
    cbp = bank_p
    if cb is not bank:
        cbp = str(work / f"bank-{case}.json")
        json.dump(cb, open(cbp, "w"))
    synth_capture.build(cb, case, work / f"case-{case}", bank_path=cbp)
    args = [cbp, str(work / f"case-{case}"), str(work / f"report-{case}.json"), "--fast", "--synthetic"]
    if case == "EA":
        ap = str(work / "answers-EA.json")
        json.dump(synth_capture.answers_EA(cb), open(ap, "w"))
        args += ["--answers", ap]
    rep = gq3_analysis.main(args)
    text_all = open(work / f"report-{case}.json").read() + open(work / f"report-{case}.txt").read()
    r = rep["rowtypes"]["ffn_in"]; q = r["quoted"]; tb = rep["text_baselines"]; pd = r["pair_decoders"]
    pri, sec = r["interaction_test"]["primary_frame_novel"], r["interaction_test"]["secondary_all_heldout"]
    lr = q["relation_final"]["layer"]
    rel = q["relation_final"]["heldout_entities_heldout_sentences"]["candidates_9"]
    rel_band = q["relation_final"]["shuffled_band"]["band"][1]
    es, ef = q["entity_subject_non_initial"], q["entity_final"]
    subj_rel = r["curves"]["subject_non_initial"][lr]["heldout_entities"]["relation"]["all"]["candidates_9"]
    interp = lambda t: {k: v["interpretation"] for k, v in t["object_sharing"]["by_relation"].items()}
    ip, isec = interp(pri), interp(sec)
    byrel = pri["object_sharing"]["by_relation"]
    uniq_cos = [v["mean_cosine_unique_object_pairs"] for v in byrel.values() if v["mean_cosine_unique_object_pairs"] is not None]
    k = {"relation_layer": lr, "entity_layer_subject": es["layer"], "entity_layer_final": ef["layer"],
         "relation": rel, "relation_shuffled_upper": rel_band,
         "entity_subject_all": es["absolute"]["all_admission"], "entity_subject_carriers": es["absolute"]["carriers_only"],
         "entity_subject_shuffled_upper": es["shuffled_band"]["band"][1], "DT_subject": es["layer_0_same_prompts_DT"]["all_admission"],
         "entity_subject_minus_layer0": es["difference_from_layer_0"]["all_admission"],
         "admission_baseline_subject_all": es["admission_reference_baseline"]["all_admission"],
         "admission_baseline_subject_carriers": es["admission_reference_baseline"]["carriers_only"],
         "entity_subject_minus_admission_baseline": es["difference_from_admission_reference_baseline"]["all_admission"],
         "entity_final_all": ef["absolute"]["all_admission"], "entity_final_shuffled_upper": ef["shuffled_band"]["band"][1],
         "relation_at_subject_non_initial": subj_rel, "final_text_bar": tb["final"]["bar_candidates_9"],
         "prefix_bar_subject_non_initial": tb["subject_non_initial"]["bar_candidates_9"],
         "primary": {"relations": pri["relations_used"], "unavailable": pri["relations_unavailable"], "statistic": pri["statistic"],
                     "p_entity": pri["null_entity_permutation"]["p"], "p_relation": pri["null_relation_permutation"]["p"],
                     "relation_null_method": pri["null_relation_permutation"]["method"], "pair_effect": pri["pair_effect"], "interpretation": ip},
         "secondary": {"statistic": sec["statistic"], "p_entity": sec["null_entity_permutation"]["p"], "p_relation": sec["null_relation_permutation"]["p"],
                       "pair_effect": sec["pair_effect"], "interpretation": isec},
         "object_sharing_primary": {n: {x: v[x] for x in ("sharing_entity_pairs", "status", "difference", "p", "pairs_with_shared_object",
                                                           "pairs_with_unique_object", "mean_cosine_shared_object_pairs", "mean_cosine_unique_object_pairs",
                                                           "interpretation_shared_object_pairs", "interpretation_unique_object_pairs")} for n, v in byrel.items()},
         "mean_cosine_unique_object_pairs_primary": (sum(uniq_cos) / len(uniq_cos) if uniq_cos else None),
         "DP": pd["DP_pair_reference"], "DC_same_candidates": pd["DC_composite_same_candidates"], "DA": pd["DA_additive_composite_supplementary"],
         "DP_minus_DC": pd["DP_minus_DC"], "DP_minus_DA": pd["DP_minus_DA_supplementary"], "pair_decoders_informative": pd["informative"],
         "resid_primary_pair_effect": rep["rowtypes"]["resid"]["interaction_test"]["primary_frame_novel"]["pair_effect"]}
    # round 2 (R4): parts of the report that had no expectation
    rr = rep["rowtypes"]["resid"]["interaction_test"]
    resid_readings = [rr["primary_frame_novel"]["reading"], rr["secondary_all_heldout"]["reading"]]
    ini = r["curves"]["subject_initial"][1]["heldout_entities"]["entity"]["heldout_sentences"]["all_admission"]
    cod = r["causal_order_diagnostic"]["subject_non_initial"]
    half = r["relation_under_entity_change"]
    half_vals = [half[h][g]["candidates_9"] for h in ("references_1_8", "references_9_16") for g in ("other_half", "heldout_entities")]
    abl = r["ablation_without_tagged"]["final"]
    k.update({"resid_readings": resid_readings, "secondary_reading": sec["reading"], "primary_reading": pri["reading"],
              "subject_initial_relations": r["relations_with_reference"]["subject_initial"], "subject_initial_entity_layer1": ini,
              "causal_order_neutral_sentences": cod["n_neutral_sentences"], "causal_order_decoder_mean_neutral": cod["decoder_mean_neutral_prefix"],
              "half_split_relation_9": half_vals, "ablation_tagged_removed": abl["tagged_sentences_removed"],
              "ablation_relation_9": abl["heldout_entities"]["relation"]["candidates_9"],
              "by_answer_interaction": pri.get("by_answer"), "by_answer_decoding": r["by_answer"],
              "inputs": rep["inputs"]})
    chance = lambda v, band: v <= band + 0.03
    no_word = "address" not in text_all.lower()
    none_objlike = lambda d: all(not v.endswith("object-like") for v in d.values())      # r7: secondary readings carry a prefix
    frame_exp = {"no pair effect (primary)": not pri["pair_effect"], "no relation object-like (primary)": none_objlike(ip)}
    exp = {
        "A": {"relation at chance": chance(rel, rel_band), "entity (subject) at chance": chance(k["entity_subject_all"], k["entity_subject_shuffled_upper"]),
              "entity (final) at chance": chance(k["entity_final_all"], k["entity_final_shuffled_upper"]),
              "no pair effect (primary)": not pri["pair_effect"], "no pair effect (secondary)": not sec["pair_effect"],
              "no relation object-like": none_objlike(ip) and none_objlike(isec)},
        "B": {"relation >= 0.90": rel >= 0.90, "entity layers >= 1": es["layer"] >= 1 and ef["layer"] >= 1,
              "entity (subject, all) >= 0.90": k["entity_subject_all"] >= 0.90, "entity (subject, carriers) >= 0.90": k["entity_subject_carriers"] >= 0.90,
              "entity (final) >= 0.90": k["entity_final_all"] >= 0.90, "DT (subject) >= 0.90": k["DT_subject"] >= 0.90,
              "admission baseline (subject, all) >= 0.90": k["admission_baseline_subject_all"] >= 0.90,
              "no pair effect (primary)": not pri["pair_effect"], "no pair effect (secondary)": not sec["pair_effect"],
              "no relation object-like": none_objlike(ip) and none_objlike(isec), "pair decoders flagged uninformative": not pd["informative"]},
        "C+": dict(frame_exp), "C-": dict(frame_exp), "C2+": dict(frame_exp), "C2-": dict(frame_exp),
        "D": {"pair effect (primary)": pri["pair_effect"], "time zone object-like (primary)": ip.get("time_zone") == "object-like",
              "relations under 10 sharing pairs unavailable": all((v["interpretation"] == "unavailable") == (v["sharing_entity_pairs"] < 10) for v in byrel.values())},
        "E": {"pair effect (primary)": pri["pair_effect"], "no relation object-like (primary, secondary)": none_objlike(ip) and none_objlike(isec),
              "time zone unresolved (primary)": ip.get("time_zone") == UNRES, "pair decoders flagged uninformative": not pd["informative"]},
        "E-low": {"pair effect (primary)": pri["pair_effect"], "composite < 0.95 (informative)": pd["DC_composite_same_candidates"] < 0.95 and pd["informative"],
                  "DP - composite >= 0.10": pd["DP_minus_DC"] >= 0.10},
        "G": {"pair effect (primary)": pri["pair_effect"],
              "every primary relation available, shared pairs object-like": all(v["status"] == "available" and v["interpretation_shared_object_pairs"] == "object-like" for v in byrel.values()),
              "unique-object pairs unresolved in every primary relation": all(v["interpretation_unique_object_pairs"] == UNRES for v in byrel.values()),
              "mean cosine of unique-object pairs >= 0.15": (k["mean_cosine_unique_object_pairs_primary"] or 0) >= 0.15},
        "F": {"final bar >= 0.35": k["final_text_bar"] >= 0.35, "prefix bar >= 0.35": k["prefix_bar_subject_non_initial"] >= 0.35,
              "relation (final) <= final bar + 0.10": rel <= k["final_text_bar"] + 0.10,
              "relation (subject) <= prefix bar + 0.10": subj_rel <= k["prefix_bar_subject_non_initial"] + 0.10,
              "entity (subject) at chance": chance(k["entity_subject_all"], k["entity_subject_shuffled_upper"]),
              "DT (subject) >= 0.90": k["DT_subject"] >= 0.90,
              "no pair effect (primary)": not pri["pair_effect"], "no pair effect (secondary)": not sec["pair_effect"]},
        "S": {},
        "N1": {"entity-permutation p < 0.01": pri["null_entity_permutation"]["p"] < 0.01,
               "relation-permutation p >= 0.01": pri["null_relation_permutation"]["p"] >= 0.01,
               "no pair effect (primary)": not pri["pair_effect"],
               "every interpretation not applicable": all(v == NA for v in ip.values())},
        "EA": {},
        "B-adm": {"admission baseline (subject, all) above 1/24": (k["admission_baseline_subject_all"] or 0) > 1 / 24,
                  "admission baseline (subject, all) below 0.90": (k["admission_baseline_subject_all"] or 1) < 0.90,
                  "difference from the admission baseline reported": k["entity_subject_minus_admission_baseline"] is not None},
    }[case]
    # round 2 (R4) expectations attached to existing cases
    if case in ("A", "E"):
        exp["residual rows: primary pair-effect flag " + ("false" if case == "A" else "true")] = k["resid_primary_pair_effect"] == (case == "E")
        exp["residual readings start 'secondary, not a finding'"] = all(x.startswith(SEC) for x in resid_readings)
    if case == "E":
        exp["secondary reading starts 'secondary, not a finding'"] = sec["reading"].startswith(SEC)
        exp["primary reading is not prefixed"] = not pri["reading"].startswith(SEC)
    if case == "A":
        exp["every primary interpretation not applicable"] = all(v == NA for v in ip.values())
        exp["half-split relation <= 0.30 in all four cells"] = all(v is not None and v <= 0.30 for v in half_vals)
    if case == "B":
        exp["sentence-initial class: exactly calling code, capital, internet domain have a reference"] = sorted(k["subject_initial_relations"]) == ["calling_code", "capital", "internet_domain"]
        exp["sentence-initial class: entity >= 0.90 at layer 1"] = (ini or 0) >= 0.90
        exp["causal order: at least one neutral-prefix sentence"] = cod["n_neutral_sentences"] >= 1
        exp["causal order: decoder mean on neutral prefixes <= 0.35"] = cod["decoder_mean_neutral_prefix"] is not None and cod["decoder_mean_neutral_prefix"] <= 0.35
        exp["half-split relation >= 0.90 in all four cells"] = all(v is not None and v >= 0.90 for v in half_vals)
        exp["ablation removes at least one tagged sentence"] = abl["tagged_sentences_removed"] >= 1
        exp["ablation: relation >= 0.90"] = (k["ablation_relation_9"] or 0) >= 0.90
    if case == "EA":
        ba, bd = pri["by_answer"], r["by_answer"]
        scored = int(((~gq3_analysis.Bank(cbp).e_build_sent) & __import__("numpy").isin(gq3_analysis.Bank(cbp).e_ent, gq3_analysis.Bank(cbp).held_ents)).sum())
        exp["answered + unanswered pairs = all pairs"] = isinstance(ba, dict) and ba["answered_pairs"] + ba["unanswered_pairs"] == pri["pairs"]
        exp["no pair is undetermined when no prompt is unresolved"] = isinstance(ba, dict) and ba["undetermined_pairs"] == 0
        ao = rep["answer_outcomes_by_relation"]
        exp["answer outcomes are reported per relation with an unresolved rate"] = isinstance(ao, dict) and len(ao) == 10 and all("unresolved_rate" in v for v in ao.values())
        exp["mean cosine of answered pairs >= 0.30"] = isinstance(ba, dict) and (ba["mean_cosine_answered"] or 0) >= 0.30
        exp["mean cosine of unanswered pairs <= 0.15"] = isinstance(ba, dict) and ba["mean_cosine_unanswered"] is not None and ba["mean_cosine_unanswered"] <= 0.15
        exp["per-outcome table sums to the scored prompts"] = isinstance(bd, dict) and all(x in bd for x in ("match", "no match", "unresolved")) and sum(bd[x]["n"] for x in bd) == scored
    exp['the word "address" is absent from the report'] = no_word
    # r7: caveats and labels the report must carry by itself
    rr2 = rep["rowtypes"]["resid"]["interaction_test"]
    every = [pri, sec, rr2["primary_frame_novel"], rr2["secondary_all_heldout"]]
    exp["every interaction result carries the synthetic-power caveat"] = all(gq3_analysis.CAVEAT_POWER in t["caveats"] for t in every)
    exp["every result without a pair effect carries the absence caveat"] = all((gq3_analysis.CAVEAT_ABSENCE in t["caveats"]) == (not t["pair_effect"]) for t in every)
    exp["the primary result states the 120-arrangement limit"] = any("120 arrangements" in c and "1/120" in c for c in pri["caveats"])
    exp["secondary and residual results carry the secondary caveat, the primary does not"] = (
        all(gq3_analysis.CAVEAT_SECONDARY in t["caveats"] for t in every[1:]) and gq3_analysis.CAVEAT_SECONDARY not in pri["caveats"])
    exp["every secondary and residual interpretation is prefixed, no primary one is"] = (
        all(v.startswith(SEC) for t in every[1:] for v in t["interpretation_by_relation"].values())
        and all(v.startswith(SEC) for t in every[1:] for o in t["object_sharing"]["by_relation"].values()
                for v in (o["interpretation"], o["interpretation_shared_object_pairs"], o["interpretation_unique_object_pairs"]) if v is not None)
        and not any(v.startswith(SEC) for v in pri["interpretation_by_relation"].values()))
    exp["the caveats are printed in the text report"] = all(c in open(work / f"report-{case}.txt").read() for c in pri["caveats"])
    res[case] = {"numbers": k, "expectations": {a: bool(v) for a, v in exp.items()}, "pass": all(exp.values()),
                 "required": case not in INFORMATION_ONLY}
# reader and reproducibility (R4): hashes recorded; a second run of case A gives a byte-identical main report
gq3_analysis.main([bank_p, str(work / "case-A"), str(work / "report-A-again.json"), "--fast", "--synthetic"])
same = open(work / "report-A.json", "rb").read() == open(work / "report-A-again.json", "rb").read()
inp = res["A"]["numbers"]["inputs"]
reader = {"main report byte-identical on a second run": same,
          "report holds bank, script and manifest hashes": all(str(inp.get(x, "")).startswith("sha256:") for x in ("bank_sha256", "analysis_script_sha256", "capture_manifest_sha256")),
          "no timing or absolute path in the main report": '"seconds"' not in open(work / "report-A.json").read() and str(work.resolve()) not in open(work / "report-A.json").read()}
res["reader"] = {"numbers": {}, "expectations": reader, "pass": all(reader.values()), "required": True}
required = [c for c in res if res[c]["required"]]
out = {"rules": gq3_analysis.RULES, "cases": res, "all_required_pass": all(res[c]["pass"] for c in required), "required_cases": required,
       "information_only_cases": sorted(INFORMATION_ONLY)}
json.dump(out, open(out_p, "w"), indent=1)
for c, v in res.items():
    print(c, "PASS" if v["pass"] else "FAIL", json.dumps({a: b for a, b in v["expectations"].items() if not b}))
print("all required pass:", out["all_required_pass"])
