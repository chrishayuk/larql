#!/usr/bin/env python3
"""GEMMA4-E4B-1's Hugging Face reference (docs/gemma4-e4b-1.md, rung R2b).

Runs the pinned transformers model in float32 on the committed token bank.
Three arms: the correct one (`use_cache=True`, which is what makes the
shared layers read their producer's keys and values), and the two the freeze
says must NOT match it:

  nc_kv   `use_cache=False`: shared layers project keys and values of their own
  nc_ple  the combined per-layer input forced to zero

Every pin is checked before a weight is read: package versions, the hashes of
the source files that define the model, the checkpoint's hash, and the token
bank, which must equal the bytes committed at the recorded commit.

    python scripts/gemma4_e4b_1_oracle.py self-test --model NAME --checkpoint DIR --out FILE.json
    python scripts/gemma4_e4b_1_oracle.py capture --model NAME --checkpoint DIR --length N --out DIR
"""

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FORECASTS = Path("docs/arch-conformance/forecasts")
FREEZE = FORECASTS / "gemma4-e4b-1-freeze.json"
BANK = FORECASTS / "gemma4-e4b-1-token-bank.json"
HARNESS_VERSION = "gemma4-e4b-1-oracle/1"
CORRECT, NC_KV, NC_PLE = "correct", "nc_kv", "nc_ple"
#: Rows of logits turned into float64 log-probabilities at a time.
ROWS = 64
#: The self-test's passage length: past two 512-token windows.
SELF_TEST_LENGTH = 1025


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 24):
            digest.update(block)
    return digest.hexdigest()


def refuse(why: str):
    raise SystemExit(f"REFUSED (instrument_failure): {why}")


def git(*args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True).stdout


def token_bank(freeze: dict, name: str) -> tuple[dict, str]:
    """The model's ids, and the commit that fixed them."""
    raw = (ROOT / BANK).read_bytes()
    commit = git("log", "-1", "--format=%H", "--", str(BANK)).decode().strip()
    if not commit or git("show", f"{commit}:{BANK}") != raw:
        refuse("the token bank differs from the committed one")
    bank = json.loads(raw)
    if bank["harness_version"] != HARNESS_VERSION or freeze["pins"]["harness_version"] != HARNESS_VERSION:
        refuse("the bank, the freeze and this harness are different versions")
    return bank["models"][name], commit


def check_pins(freeze: dict, name: str, checkpoint: Path) -> dict:
    import safetensors
    import torch
    import transformers

    pins = freeze["pins"]["oracle_primary"]
    found = {
        "python": platform.python_version(),
        "transformers": transformers.__version__,
        "torch": torch.__version__.split("+")[0],
        "numpy": np.__version__,
        "safetensors": safetensors.__version__,
    }
    for key, value in found.items():
        if value != pins[key]:
            refuse(f"{key} is {value}, pinned {pins[key]}")
    site = Path(transformers.__file__).parent.parent
    for file, pinned in pins["file_sha256"].items():
        if sha256(site / file) != pinned:
            refuse(f"{file} differs from its pin")
    weights = sha256(checkpoint / "model.safetensors")
    pinned = freeze["pins"]["checkpoints"][name]
    if weights != pinned["model.safetensors"]["lfs_sha256"]:
        refuse(f"model.safetensors is {weights}")
    return {**found, "checkpoint_revision": pinned["revision"], "checkpoint_sha256": weights}


class Oracle:
    def __init__(self, checkpoint: Path):
        import torch
        from transformers import Gemma4ForConditionalGeneration

        self.torch = torch
        torch.set_grad_enabled(False)
        self.model = Gemma4ForConditionalGeneration.from_pretrained(
            checkpoint, dtype=torch.float32, attn_implementation="eager", device_map="cpu"
        ).eval()
        self.text = self.model.model.language_model
        for name, parameter in self.model.named_parameters():
            # A composite checkpoint can ignore `dtype=`: assert, never trust.
            if parameter.dtype != torch.float32:
                refuse(f"{name} loaded as {parameter.dtype}")
        self.softcap = self.model.config.get_text_config().final_logit_softcapping

    def logits(self, hidden) -> np.ndarray:
        rows = []
        for start in range(0, hidden.shape[1], ROWS):
            out = self.model.lm_head(hidden[:, start : start + ROWS])
            rows.append((self.torch.tanh(out / self.softcap) * self.softcap)[0].numpy())
        return np.concatenate(rows)

    def forward(self, ids: list[int], arm: str = CORRECT, cache=None, taps: dict | None = None):
        """`(logits [positions, vocab], cache)`; `taps` collects planes and slices."""
        original = self.text.project_per_layer_inputs

        def projected(*args, **kwargs):
            slices = original(*args, **kwargs)
            if taps is not None:
                taps["slices"] = slices[0].numpy().copy()
            return slices * 0 if arm == NC_PLE else slices

        hooks = []
        if taps is not None:
            planes = taps.setdefault("planes", [])
            first = self.text.layers[0]
            hooks.append(first.register_forward_pre_hook(lambda _, a: planes.append(a[0][0].numpy().copy())))
            for layer in self.text.layers:
                keep = lambda _, __, out: planes.append((out[0] if isinstance(out, tuple) else out)[0].numpy().copy())
                hooks.append(layer.register_forward_hook(keep))
        self.text.project_per_layer_inputs = projected
        try:
            out = self.text(
                input_ids=self.torch.tensor([ids]), past_key_values=cache, use_cache=arm != NC_KV
            )
        finally:
            del self.text.project_per_layer_inputs
            for hook in hooks:
                hook.remove()
        if taps is not None:
            shared = getattr(out.past_key_values, "shared_layers", {})
            taps["producers"] = sorted(shared)
        return self.logits(out.last_hidden_state), out.past_key_values


def log_softmax(rows: np.ndarray) -> np.ndarray:
    rows = rows.astype(np.float64)
    rows -= rows.max(axis=-1, keepdims=True)
    return rows - np.log(np.exp(rows).sum(axis=-1, keepdims=True))


def drift(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per position, the largest |Δ log-probability| over the vocabulary."""
    if a.shape != b.shape:
        refuse(f"{a.shape} against {b.shape}")
    parts = [
        np.abs(log_softmax(a[i : i + ROWS]) - log_softmax(b[i : i + ROWS])).max(axis=-1)
        for i in range(0, len(a), ROWS)
    ]
    return np.concatenate(parts)


def summary(per_position: np.ndarray) -> dict:
    return {
        "positions": len(per_position),
        "max": float(per_position.max()),
        "median": float(np.median(per_position)),
        "min": float(per_position.min()),
    }


def self_consistency(oracle: Oracle, ids: list[int], prefill: int, decode: int) -> dict:
    """C-ORACLE-SELF: the reference's cached decode against its own fresh run."""
    fresh, _ = oracle.forward(ids[: prefill + decode])
    _, cache = oracle.forward(ids[:prefill])
    rows = []
    for position in range(prefill, prefill + decode):
        row, cache = oracle.forward(ids[position : position + 1], cache=cache)
        rows.append(row)
    return summary(drift(np.concatenate(rows), fresh[prefill:]))


def self_test(oracle: Oracle, freeze: dict, bank: dict) -> dict:
    gate = freeze["tolerances"]["V1_reference_vs_hf"]["max_abs_dlogprob_nats"]
    ids = bank["passage"]["ids"]
    taps: dict = {}
    correct, _ = oracle.forward(ids[:SELF_TEST_LENGTH], taps=taps)
    controls = {}
    for arm in (NC_KV, NC_PLE):
        wrong, _ = oracle.forward(ids[:SELF_TEST_LENGTH], arm=arm)
        controls[arm] = summary(drift(wrong, correct))
        controls[arm]["seen"] = controls[arm]["max"] > gate
    cases = freeze["test_cases"]["long_sequences"]["teacher_forced_decode"]
    self_runs = [
        {"prefill": c["prefill"], "decode": c["decode"]}
        | self_consistency(oracle, ids, c["prefill"], c["decode"])
        for c in cases
    ]
    return {
        "gate_nats": gate,
        "controls_length": SELF_TEST_LENGTH,
        "controls": controls,
        "producers": taps["producers"],
        "planes": len(taps["planes"]),
        "slices_shape": list(taps["slices"].shape),
        "oracle_self_consistency_report_only": self_runs,
        "verdict": "pass" if all(c["seen"] for c in controls.values()) else "fail",
    }


def capture(oracle: Oracle, ids: list[int], out: Path) -> dict:
    """Logits, planes and slices as little-endian f32, for one comparison."""
    out.mkdir(parents=True)
    taps: dict = {}
    logits, _ = oracle.forward(ids, taps=taps)
    logits.astype("<f4").tofile(out / "logits.f32")
    for index, plane in enumerate(taps["planes"]):
        plane.astype("<f4").tofile(out / f"layer_{index:03d}.f32")
    taps["slices"].astype("<f4").tofile(out / "slices.f32")
    return {
        "positions": len(ids),
        "ids": ids,
        "vocab": logits.shape[1],
        "planes": len(taps["planes"]),
        "slices_shape": list(taps["slices"].shape),
        "producers": taps["producers"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=("self-test", "capture"))
    parser.add_argument("--model", required=True, help="the checkpoint's name in the freeze")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--length", type=int, help="a prefix of the passage")
    which.add_argument("--chat", type=int, help="a chat prompt's index")
    args = parser.parse_args()
    if args.out.exists():
        refuse(f"{args.out} exists; runs are appended, never replaced")

    freeze = json.loads((ROOT / FREEZE).read_text())
    bank, commit = token_bank(freeze, args.model)
    pins = check_pins(freeze, args.model, args.checkpoint)
    oracle = Oracle(args.checkpoint)
    record = {
        "harness_version": HARNESS_VERSION,
        "command": args.command,
        "model": args.model,
        "token_bank_commit": commit,
        "oracle_pins": pins,
        "hardware": {"machine": platform.machine(), "system": platform.platform()},
    }
    if args.command == "self-test":
        record |= self_test(oracle, freeze, bank)
        args.out.write_text(json.dumps(record, indent=2) + "\n")
        print(json.dumps(record, indent=2))
        sys.exit(0 if record["verdict"] == "pass" else 1)
    if args.chat is None and args.length is None:
        parser.error("capture needs --length or --chat")
    ids = bank["passage"]["ids"][: args.length] if args.chat is None else bank["chat"][args.chat]["ids"]
    if args.length and len(ids) != args.length:
        refuse(f"the passage holds {len(ids)} ids, not {args.length}")
    record |= capture(oracle, ids, args.out)
    (args.out / "record.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
