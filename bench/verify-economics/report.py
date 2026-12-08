#!/usr/bin/env python3
"""Validate a completed fixed-prefix probe and report cost by width and stage."""
import argparse
import json
import math
from pathlib import Path
import re
import statistics


def positive(value):
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value) and value > 0


def reading_valid(reading, samples):
    if reading.get("samples") != samples:
        return False
    for field in ("wall", "gpu"):
        raw = reading.get(f"raw_{field}_ms", [])
        if len(raw) != samples or not all(positive(x) for x in raw):
            return False
        if not math.isclose(reading.get(f"{field}_ms", -1), statistics.mean(raw), rel_tol=1e-9):
            return False
    raw = reading.get("raw_truncate_ms", [])
    return len(raw) == samples and all(math.isfinite(x) and x >= 0 for x in raw)


def plateau_valid(warm, tolerance):
    if warm.get("plateau") is not True:
        return False
    for field in ("batch_ms", "batch_gpu_ms"):
        batches = warm.get(field, [])
        if (len(batches) < 3 or not all(positive(x) for x in batches)
                or max(batches[-3:]) / min(batches[-3:]) - 1 > tolerance):
            return False
    return True


def bracket_reasons(block, meta):
    reasons = []
    arms = block.get("arms", [])
    if len(arms) != 3:
        return ["missing control/candidate/control"]
    if not all(reading_valid(a.get("reading", {}), meta["samples"]) for a in arms):
        return ["missing, truncated, nonfinite, or inconsistent raw readings"]
    tolerance = meta["tolerance"]
    for arm in arms:
        warm = arm.get("warmup", {})
        if not plateau_valid(warm, tolerance):
            reasons.append("warmup did not plateau")
    for metric in ("wall_ms", "gpu_ms"):
        before, after = arms[0]["reading"][metric], arms[2]["reading"][metric]
        if max(before, after) / min(before, after) - 1 > tolerance:
            reasons.append(f"{metric} controls drifted")
    if block.get("instrument_valid") is not True:
        reasons.append("probe marked bracket void")
    return sorted(set(reasons))


def stages(lines):
    """The public runtime report uses ms/tok even for verify blocks.

    Its header, not that column label, specifies the denominator. These
    records contain exactly one fixed width, so each value is ms per block.
    """
    result = {}
    for line in lines:
        if "WARNING" in line:
            raise ValueError("profile counter overflow")
        match = re.match(r"\s+([a-z][a-z_.]*)\s+(\d+(?:\.\d+)?)\s+\d+(?:\.\d+)?%", line)
        if match:
            result[match[1]] = float(match[2])
    if not result:
        raise ValueError("missing stage attribution")
    # Single-row execution reports O-projection separately; rows execution
    # folds it into attn.out. Normalize before comparing like with like.
    if "attn.o_proj" in result:
        result["attn.out"] = result.get("attn.out", 0.0) + result.pop("attn.o_proj")
    for part in ("ffn.gate_up", "ffn.down"):
        if part in result:
            result["ffn.dense"] = result.get("ffn.dense", 0.0) + result.pop(part)
    return result


def load(path):
    records = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if not records or records[-1].get("kind") != "complete":
        raise ValueError("run is incomplete; no performance report")
    metas = [r for r in records if r.get("kind") == "metadata"]
    if len(metas) != 1 or metas[0].get("schema") != 1:
        raise ValueError("expected one schema-1 metadata record")
    meta = metas[0]
    if not positive(meta["tolerance"]) or meta["tolerance"] > 0.01:
        raise ValueError("tolerance must be positive and no looser than 1%")
    blocks = [r for r in records if r.get("kind") == "bracket"]
    expected = {(r, w) for r in range(1, meta["rounds"] + 1) for w in meta["rows"]}
    if (len(blocks) != len(expected)
            or {(b["round"], b["rows"]) for b in blocks} != expected
            or any(b["depth"] != meta["depth"] for b in blocks)):
        raise ValueError("missing, duplicate, or mismatched brackets")
    profiles = [r for r in records if r.get("kind") == "profile"]
    expected_profiles = {("step", 1)} | {("verify", w) for w in meta["rows"]}
    if (len(profiles) != len(expected_profiles)
            or {(p["arm"], p["rows"]) for p in profiles} != expected_profiles
            or any(p["depth"] != meta["depth"] for p in profiles)):
        raise ValueError("missing, duplicate, or mismatched profiles")
    for profile in profiles:
        if not reading_valid(profile.get("reading", {}), meta["profile_samples"]):
            raise ValueError("profile raw readings are incomplete or inconsistent")
        headers = [re.search(r"stage profile over (\d+)", line)
                   for line in profile["stage_report"]]
        counts = [int(m[1]) for m in headers if m]
        if counts != [meta["profile_samples"]]:
            raise ValueError("profile counter sample count differs from requested count")
    return meta, blocks, profiles


def render(path):
    meta, blocks, profiles = load(path)
    out = [f"# VERIFY-N fixed-prefix cost: {meta['model']}", "",
           f"KV depth: {meta['depth']}. Format: {meta['format']}. "
           f"{meta['samples']} samples per arm; {meta['rounds']} brackets per width.", "",
           "This is a fixed-prefix replay diagnostic, not an end-to-end speculative "
           "speedup or an MLX comparison. Baseline steps are serialized; rollback "
           "discards their prepared successors. Profiled timings are attribution only.", "",
           "External AC/full-charge and peer-exclusivity evidence is required before "
           "promoting any timings. Agreement between controls alone does not establish it.", "",
           "| Rows | Valid / total | GPU block / step | Serialized wall block / step | GPU block ms |",
           "|---:|---:|---:|---:|---:|"]
    for width in meta["rows"]:
        group = [b for b in blocks if b["rows"] == width]
        valid = [b for b in group if not bracket_reasons(b, meta)]
        if not valid:
            out.append(f"| {width} | 0 / {len(group)} | — | — | — |")
            continue
        def ratios(metric):
            return [b["arms"][1]["reading"][metric] / statistics.mean([
                b["arms"][0]["reading"][metric], b["arms"][2]["reading"][metric]]) for b in valid]
        gpu = ratios("gpu_ms")
        wall = ratios("wall_ms")
        times = [b["arms"][1]["reading"]["gpu_ms"] for b in valid]
        out.append(f"| {width} | {len(valid)} / {len(group)} | {statistics.median(gpu):.4f} "
                   f"({min(gpu):.4f}–{max(gpu):.4f}) | {statistics.median(wall):.4f} "
                   f"| {statistics.median(times):.4f} |")
    out += ["", "Values are medians of valid brackets only; parentheses show their full ratio range.",
            "Invalid brackets are retained below, never averaged into a result.", "",
            "| Round | Rows | Status | Wall controls ms | GPU controls ms |",
            "|---:|---:|---|---|---|"]
    for b in blocks:
        why = bracket_reasons(b, meta)
        a, _, z = b["arms"]
        out.append(f"| {b['round']} | {b['rows']} | {'; '.join(why) if why else 'instrument valid'} "
                   f"| {a['reading']['wall_ms']:.6f} / {z['reading']['wall_ms']:.6f} "
                   f"| {a['reading']['gpu_ms']:.6f} / {z['reading']['gpu_ms']:.6f} |")
    parsed = [stages(p["stage_report"]) for p in profiles]
    labels = ["step" if p["arm"] == "step" else f"verify-{p['rows']}" for p in profiles]
    names = list(dict.fromkeys(name for p in parsed for name in p))
    out += ["", "Profiled GPU milliseconds per step or fixed-width block:", "",
            "| Stage | " + " | ".join(labels) + " |",
            "|---|" + "---:|" * len(labels)]
    for name in names:
        out.append(f"| {name} | " + " | ".join(f"{p[name]:.3f}" if name in p else "—" for p in parsed) + " |")
    unstable = [label for label, p in zip(labels, profiles)
                if not plateau_valid(p.get("warmup", {}), meta["tolerance"])]
    if unstable:
        out += ["", "Profile warmup did not plateau for: " + ", ".join(unstable)
                + ". These columns are unstable diagnostics; do not infer scaling ratios from them."]
    out += ["", "`attn.out` includes O-projection and `ffn.dense` includes gate/up and down "
            "projections in every column. `ffn.routed` includes "
            "routing, expert projections, activation, and combine; this profiler cannot "
            "separate those internal operations. Stage gaps and host residuals remain "
            "in the raw JSONL; they must not be attributed to expert arithmetic.", "",
            "No acceptance rate is measured here. Use matching unprofiled prompt-lookup "
            "runs to evaluate realized throughput, including single steps and proposal overhead."]
    return "\n".join(out) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = render(args.jsonl)
    if args.output:
        args.output.write_text(report)
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
