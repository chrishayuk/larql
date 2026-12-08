"""GRAPH-ADDR-0 GQ2: apply the frozen pass criteria. Reads manifests, the index and file hashes only.
It never loads an activation row. Usage: check_gq2.py RUN_A RUN_B BANK OUT.json"""
import json, sys, hashlib, pathlib
A, B, bank_p, out = map(pathlib.Path, sys.argv[1:5])
bank = json.load(open(bank_p)); cells = bank["cells"]
ma, mb = (json.load(open(d / "manifest.json")) for d in (A, B))
ia, ib = ([json.loads(l) for l in open(d / "index.jsonl")] for d in (A, B))
sha = lambda p: "sha256:" + hashlib.sha256(open(p, "rb").read()).hexdigest()
files = ["ffn_in.f32", "resid.f32", "a_rows.f32", "index.jsonl"]
tok = sum(len(c["token_ids"]) for c in cells)
c = {
 "1_logits_identical_with_capture": ma["steps_differing_with_capture"] == 0 and mb["steps_differing_with_capture"] == 0,
 "2_runs_identical_captures": all(ma["sha256"][f] == mb["sha256"][f] for f in files),
 "2_runs_identical_logits": [r["step_logit_sha256"] for r in ia] == [r["step_logit_sha256"] for r in ib],
 "3_row_counts": ma["positions"] == tok == mb["positions"] and all(m["bytes"][f] == m["expected_bytes"][f] for m in (ma, mb) for f in files[:3]),
 "3_expected_bytes_formula": ma["expected_bytes"]["ffn_in.f32"] == tok * ma["layers"] * ma["hidden"] * 4 and ma["expected_bytes"]["a_rows.f32"] == tok * len(ma["a_layers"]) * ma["width"] * 4,
 "4_hashes_recomputed": all(sha(d / f) == m["sha256"][f] for d, m in ((A, ma), (B, mb)) for f in files),
 "4_manifest_complete": all(m["status"] == "complete" and m["bank_sha256"] == sha(bank_p) and m["env"]["LARQL_CPU_MAX_FORMAT"] == "bf16" and m["executable_sha256"] for m in (ma, mb)) and ma["executable_sha256"] == mb["executable_sha256"],
 "5_token_ids": [r["token_ids"] for r in ia] == [c_["token_ids"] for c_ in cells] and [r["id"] for r in ia] == [c_["id"] for c_ in cells],
}
res = {"criteria": c, "pass": all(c.values()), "prompts": len(cells), "token_positions": tok, "token_steps_compared": sum(r["n"] for r in ia),
       "layers": ma["layers"], "hidden": ma["hidden"], "width": ma["width"], "a_layers": ma["a_layers"], "bytes": ma["bytes"],
       "executable_sha256": ma["executable_sha256"], "bank_sha256": ma["bank_sha256"]}
json.dump(res, open(out, "w"), indent=1); print(json.dumps(res, indent=1))
