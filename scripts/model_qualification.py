"""Qualify one base-model checkpoint end to end and record the evidence.

usage:
  python3 -I scripts/model_qualification.py --repo openai-community/gpt2 \
      --revision <sha> --larql <binary> --work <dir> --out-dir <dir>

One record per checkpoint revision, one stage per claim of the compatibility
matrix. A stage is PASS, FAIL, or REFUSED with the engine's own words; nothing
is inferred from another stage.

  admission     `vindex3 plan` admits text generation
  encoding      `vindex3 encode`, then `vindex3 inspect` finds it coherent
  parity        teacher-forced logits at every position of every case, per
                execution arm, against one transformers f32 forward over the
                same token ids
  tokens        LQL feeds a raw prompt the ids the HF tokenizer gives it
  inspection    LQL: PREVIOUS TOKEN, LENS, CAPTURE HEAD OUTPUT
  transplant    the donor's last-layer residual, written at the recipient's
                last position, must give the donor's own prediction
  ablation      zeroing a head must change the prediction, and must fire
  edge          the strongest previous-token head run as a fixed edge
                (WITH EDGE): an approximation, so its error is recorded, and
                only firing is gated
  performance   greedy decode per arm: ms/token over the last half, peak
                memory, and the machine's load average beside them. A record
                of one run on a shared machine, not a benchmark

`hf_equivalence.py` is the stricter registry gate for chat models with a
sliding window; this driver shares its metric, not its case set.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import equivalence_metrics as m  # noqa: E402

sys.modules["torchvision"] = None
import torch  # noqa: E402
import transformers  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer  # noqa: E402

SCHEMA = "model-qualification/1"
PASS, FAIL, REFUSED = "PASS", "FAIL", "REFUSED"
#: arm -> (`--backend`, extra flags, largest admissible |delta logprob|).
#: The f32 interpreter is held to the registry's error gate. The others may
#: run reduced precision by declaration, so they are held to the wider
#: production tolerance. On every arm the top-1 token must also agree
#: wherever the oracle's own margin exceeds the arm's tie tolerance.
ARMS = {
    "reference": ("reference", [], m.REFERENCE_MAX_ABS_LOGPROB),
    "production-stored": ("production", ["--representation-source", "stored"], None),
    "production": ("production", [], None),
    "metal-device": ("metal", [], None),
    "metal-lowered-f16": ("metal-lowered-f16", [], None),
}
LENGTHS = (8, 64, 300)
#: Past a sliding window by this much, when one is declared and affordable.
WINDOW_OVERHANG, LONGEST_CASE = 16, 1200
PASSAGE = (
    "The river rises in the hills to the north and runs south through farmland, "
    "past three market towns and a cathedral city, before it widens into a broad "
    "estuary where the tide comes in twice a day. In the spring the water is high "
    "and brown with soil from the fields; by late summer it runs clear and slow, "
    "and children swim from the shingle banks below the old stone bridge. "
)
DONOR, RECIPIENT = "The capital of Italy is", "The capital of France is"
#: `lql --json` rounds nothing, so the two runs may differ only by the
#: stepped and batched paths' own arithmetic.
TRANSPLANT_TOLERANCE = 1e-4
TOP = 5
PICKLE = "pytorch_model.bin"
TOKENIZER = "tokenizer.json"
GENERATE = 32
STEADY = re.compile(r"steady \(last half\):\s+([\d.]+) ms/token")
PEAK = re.compile(r"(\d+)\s+peak memory footprint")


def safetensors_source(source: Path, work: Path, name: str) -> tuple[Path, str | None]:
    """The checkpoint itself, or a safetensors copy of one that ships only a
    PyTorch pickle. `weights_only` loading runs no code from the file, and
    tied tensors are written once, as transformers saves them. A repository
    that old may predate `tokenizer.json` too; transformers builds one from
    the vocabulary files it does ship."""
    if any(source.glob("*.safetensors")):
        return source, None
    out = work / f"{name}.safetensors-copy"
    if not out.exists():
        out.mkdir()
        for f in source.iterdir():
            if f.suffix in (".json", ".txt", ".model"):
                (out / f.name).write_bytes(f.read_bytes())
        state = torch.load(source / PICKLE, map_location="cpu", weights_only=True)
        seen: dict = {}
        for key, tensor in state.items():
            seen.setdefault((tensor.data_ptr(), tuple(tensor.shape)), (key, tensor.contiguous()))
        save_file(dict(seen.values()), out / "model.safetensors", metadata={"format": "pt"})
    note = f"converted from {PICKLE} (weights_only); LARQL reads safetensors only"
    if not (source / TOKENIZER).exists():
        if not (out / TOKENIZER).exists():
            AutoTokenizer.from_pretrained(source).backend_tokenizer.save(str(out / TOKENIZER))
        note += f"; {TOKENIZER} written by transformers from the vocabulary files"
    return out, note


def run(cmd: list, **kw) -> subprocess.CompletedProcess:
    return subprocess.run([str(c) for c in cmd], capture_output=True, text=True, **kw)


def last_error(done: subprocess.CompletedProcess) -> str:
    lines = [l for l in (done.stderr + done.stdout).splitlines() if l.strip()]
    return " | ".join(lines[-2:])[:600]


def cases(tokenizer, config) -> dict[str, list[int]]:
    text = getattr(config, "text_config", None) or config
    limit = getattr(text, "max_position_embeddings", None) or LONGEST_CASE
    body = tokenizer(PASSAGE, add_special_tokens=False)["input_ids"]
    head = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
    lengths = {f"n{n}": n for n in LENGTHS if n <= limit}
    window = getattr(text, "sliding_window", None) or getattr(text, "window_size", None)
    if window and window + WINDOW_OVERHANG <= min(limit, LONGEST_CASE):
        lengths["past_window"] = window + WINDOW_OVERHANG
    return {name: (head + body * (n // len(body) + 1))[:n] for name, n in lengths.items()}


def parity(larql: Path, container: Path, ids: dict, oracle: dict, work: Path, arm: str, longest: int) -> dict:
    """`longest` caps the interpreter arm, which is slow; what it skipped is
    on the record."""
    backend, flags, gate = ARMS[arm]
    tie = m.TIE_TOLERANCE["reference" if gate else "production"]
    gate = gate or tie
    out = {"status": PASS, "cases": {}, "skipped": []}
    for name, tokens in ids.items():
        if arm == "reference" and len(tokens) > longest:
            out["skipped"].append(name)
            continue
        dump = work / f"{arm}-{name}.f32"
        done = run([larql, "vindex3", "exec", container, "--backend", backend, *flags,
                    "--tokens", ",".join(map(str, tokens)), "--logit-dump", dump])
        if done.returncode != 0:
            return {"status": REFUSED, "case": name, "reason": last_error(done)}
        rows = np.fromfile(dump, dtype="<f4").reshape(len(tokens), -1)
        dump.unlink()
        hf = m.log_softmax64(oracle[name])
        if rows.shape != hf.shape:
            return {"status": FAIL, "case": name, "reason": f"shape {rows.shape} vs {hf.shape}"}
        got = m.log_softmax64(rows)
        error = np.abs(got - hf).max(axis=-1)
        order = np.sort(hf, axis=-1)
        margin = order[:, -1] - order[:, -2]
        wrong = got.argmax(-1) != hf.argmax(-1)
        decided_wrong = np.flatnonzero(wrong & (margin > tie))
        ok = np.isfinite(error).all() and not len(decided_wrong) and error.max() <= gate
        out["cases"][name] = {
            "positions": len(tokens), "max_abs_logprob": float(error.max()),
            "median_abs_logprob": float(np.median(error)),
            "top1_agree": int((~wrong).sum()), "top1_wrong_beyond_tie": decided_wrong.tolist(),
        }
        if not ok:
            out["status"] = FAIL
    out["max_abs_logprob"] = max(c["max_abs_logprob"] for c in out["cases"].values())
    return out


def forward(source: Path, text, ids: dict, dtype) -> dict:
    text.dtype = dtype
    load = dict(dtype=dtype, attn_implementation="eager", output_loading_info=True)
    model, info = AutoModelForCausalLM.from_pretrained(source, config=text, **load)
    if info["missing_keys"]:
        # A checkpoint with an image half can hold the text weights under names
        # only its full class maps. Text input alone never runs that half.
        model, info = AutoModelForCausalLM.from_pretrained(source, **load)
    if info["missing_keys"] or info["mismatched_keys"]:
        raise SystemExit(f"the oracle did not load: {info}")
    if {p.dtype for p in model.parameters()} != {dtype}:
        raise SystemExit(f"the oracle is not {dtype}")
    with torch.no_grad():
        return {k: model.eval()(torch.tensor([v]), use_cache=False).logits[0].double().numpy() for k, v in ids.items()}


class Lql:
    def __init__(self, larql: Path, container: Path):
        self.larql, self.container = larql, container

    def __call__(self, *statements: str) -> list[dict]:
        done = run([self.larql, "lql", "--json",
                    f'USE "{self.container}"; ' + " ".join(f"{s};" for s in statements)])
        if done.returncode != 0:
            raise RuntimeError(last_error(done))
        rows = [json.loads(l) for l in done.stdout.splitlines() if l.strip()][1:]
        refused = [r for r in rows if not r["ok"]]
        if refused:
            raise RuntimeError(json.dumps(refused[0])[:600])
        return rows


def attempt(stage) -> dict:
    try:
        return stage()
    except RuntimeError as refusal:
        return {"status": REFUSED, "reason": str(refusal)}


def predictions(row: dict) -> dict[int, float]:
    """token id -> logprob, best first."""
    return {p["id"]: p["logprob"] for p in row["data"]["runs"][0]["top"]}


def fired(row: dict, kind: str) -> int:
    return row["data"]["runs"][0]["interventions"][kind]["fired"]


def performance(larql: Path, container: Path, tokens: list[int], arm: str) -> dict:
    backend, flags, _ = ARMS[arm]
    done = run(["/usr/bin/time", "-l", larql, "vindex3", "exec", container, "--backend", backend, *flags,
                "--tokens", ",".join(map(str, tokens)), "--generate", GENERATE])
    steady, peak = STEADY.search(done.stdout + done.stderr), PEAK.search(done.stderr)
    if done.returncode != 0 or not steady:
        return {"status": REFUSED, "reason": last_error(done)}
    return {"status": PASS, "steady_ms_per_token": float(steady[1]),
            "peak_memory_bytes": int(peak[1]) if peak else None, "load_average_1m": os.getloadavg()[0]}


def lql_stages(lql: Lql, tokenizer, layers: int) -> dict:
    ids = {p: tokenizer(p)["input_ids"] for p in (RECIPIENT, DONOR)}
    at, donor_at = len(ids[RECIPIENT]) - 1, len(ids[DONOR]) - 1
    infer = f'INFER "{RECIPIENT}"'
    state: dict = {}

    def tokens():
        fed = {p: r["data"]["prompt"]["ids"] for p, r in zip(ids, lql(*(f'INFER "{p}"' for p in ids)))}
        return {"status": PASS if fed == ids else FAIL, "larql": fed[RECIPIENT], "hf": ids[RECIPIENT]}

    def inspection():
        # The heads come from the program: a hybrid's linear-attention
        # layers have none, and LQL refuses to read one there.
        prev, lens = lql(f'PREVIOUS TOKEN "{PASSAGE[:200]}" TOP 5', f'LENS "{RECIPIENT}" LAYERS ALL TOP 1')
        state["previous"] = prev["data"]
        lql(f'CAPTURE HEAD OUTPUT FROM "{RECIPIENT}" AT POSITION {at} HEAD {prev["data"]["heads"][0]["head"]} AS h')
        return {"status": PASS, "previous_token_heads": prev["data"]["heads"],
                "lens": [{"layer": r["layer"], "top": r["top"][0]} for r in lens["data"]["rows"]]}

    def transplant():
        rows = lql(f'CAPTURE RESIDUAL FROM "{DONOR}" AT POSITION {donor_at} LAYER {layers - 1} AS r',
                   f"{infer} WITH RESIDUAL r LAYER {layers - 1} AT POSITION {at} TOP {TOP}",
                   f'INFER "{DONOR}" TOP {TOP}', f"{infer} TOP {TOP}")
        moved, donor, plain = (predictions(r) for r in rows[1:])
        worst = max(abs(moved.get(k, -math.inf) - p) for k, p in donor.items())
        ok = worst <= TRANSPLANT_TOLERANCE and moved != plain and fired(rows[1], "residual") == 1
        return {"status": PASS if ok else FAIL, "max_abs_logprob": worst,
                "donor": donor, "transplanted": moved, "untouched": plain}

    def ablation():
        name = state["previous"]["heads"][0]["head"]
        rows = lql(f"{infer} TOP {TOP}", f"{infer} WITH ZERO HEAD {name} TOP {TOP}")
        plain, cut = map(predictions, rows)
        ok = cut != plain and fired(rows[1], "heads") == at + 1
        return {"status": PASS if ok else FAIL, "head": name, "untouched": plain, "ablated": cut}

    def edge():
        head = state["previous"]["heads"][0]
        name = head["head"]
        plain, fixed = lql(f"{infer} TOP {TOP}", f"{infer} WITH EDGE HEAD {name} OFFSET 1 TOP {TOP}")
        a, b = predictions(plain), predictions(fixed)
        shared = [abs(b[k] - a[k]) for k in a if k in b]
        return {"status": PASS if fired(fixed, "edges") else FAIL, "head": name, "score": head["score"],
                "max_abs_logprob_on_shared_top": max(shared, default=None), "shared_top": len(shared),
                "top1_kept": max(a, key=a.get) == max(b, key=b.get)}

    out = {"tokens": attempt(tokens), "inspection": attempt(inspection), "transplant": attempt(transplant)}
    for name, stage in (("ablation", ablation), ("edge", edge)):
        out[name] = attempt(stage) if "previous" in state else {"status": REFUSED, "reason": "no head scores"}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--larql", required=True, type=Path)
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--reference-max-length", type=int, default=LONGEST_CASE)
    ap.add_argument("--reference-activation", metavar="NAME",
                    help="run Hugging Face with this hidden_act, for a config word its versions read differently")
    args = ap.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    name = args.repo.replace("/", "--") + "@" + args.revision[:12]
    source = Path(snapshot_download(args.repo, revision=args.revision,
                                    allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", PICKLE],
                                    ignore_patterns=["onnx/*", "runs/*"]))
    source, conversion = safetensors_source(source, args.work, name)
    record = {"schema": SCHEMA, "repo": args.repo, "revision": args.revision,
              "started": datetime.now(timezone.utc).isoformat(),
              "larql": run([args.larql, "--version"]).stdout.strip(),
              "oracle": f"transformers {transformers.__version__} f64 eager, torch {torch.__version__}",
              "source_conversion": conversion, "stages": {}}
    stages = record["stages"]

    def finish() -> None:
        path = args.out_dir / f"{name}.json"
        path.write_text(json.dumps(record, indent=1) + "\n")
        flat = {k: v["status"] if "status" in v else {a: r["status"] for a, r in v.items()} for k, v in stages.items()}
        print(json.dumps({"model": name, **flat}))

    planned = run([args.larql, "vindex3", "plan", source, "--capability", "text-generation"])
    stages["admission"] = {"status": PASS if planned.returncode == 0 else REFUSED}
    if planned.returncode != 0:
        stages["admission"]["reason"] = last_error(planned)
        return finish()

    container = args.work / f"{name}.vindex3"
    if not container.exists():
        encoded = run([args.larql, "vindex3", "encode", source, "--output", container, "--capability", "text-generation"])
        if encoded.returncode != 0:
            stages["encoding"] = {"status": REFUSED, "reason": last_error(encoded)}
            return finish()
    seen = run([args.larql, "vindex3", "inspect", container])
    stages["encoding"] = {"status": PASS if seen.returncode == 0 and "container coherent" in seen.stderr else FAIL,
                          "verdict": last_error(seen)}

    config, tokenizer = AutoConfig.from_pretrained(source), AutoTokenizer.from_pretrained(source)
    ids = cases(tokenizer, config)
    # A composite checkpoint's text sub-config carries its own dtype, which
    # wins over the argument: asked for f32, Qwen3.5 loads as bf16.
    text = getattr(config, "text_config", None) or config
    if args.reference_activation:
        record["reference_activation"] = {"declared": text.hidden_act, "ran": args.reference_activation}
        text.hidden_act = args.reference_activation
    oracle = forward(source, text, ids, torch.float64)
    f32 = forward(source, text, ids, torch.float32)
    # What Hugging Face's own f32 forward is off by, so a reader can tell an
    # engine's error from the arithmetic's.
    record["hf_f32_max_abs_logprob"] = {
        k: float(np.abs(m.log_softmax64(f32[k]) - m.log_softmax64(oracle[k])).max()) for k in ids}
    del f32
    stages["parity"] = {arm: parity(args.larql, container, ids, oracle, args.work, arm, args.reference_max_length)
                        for arm in args.arms.split(",")}
    stages["performance"] = {arm: performance(args.larql, container, ids["n8"], arm)
                             for arm in args.arms.split(",") if stages["parity"][arm]["status"] != REFUSED}
    stages.update(lql_stages(Lql(args.larql, container), tokenizer, text.num_hidden_layers))
    finish()


if __name__ == "__main__":
    main()
