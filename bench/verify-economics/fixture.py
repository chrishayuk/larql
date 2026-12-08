#!/usr/bin/env python3
"""Freeze an existing prompt and greedy continuation as real replay token IDs."""
import argparse
import json
from pathlib import Path
import re

from build import sha256


def make_fixture(prompt, greedy):
    text = prompt.read_text().strip()
    ids = json.loads(text if text.startswith("[") else f"[{text}]")
    matches = re.findall(r"^generated ids: (\[.*\])$", greedy.read_text(), re.MULTILINE)
    if len(matches) != 1:
        raise ValueError("expected exactly one generated-ID record")
    continuation = json.loads(matches[0])
    if not ids or not continuation or any(type(t) is not int or not 0 <= t <= 0xffffffff
                                        for t in ids + continuation):
        raise ValueError("fixture must contain nonempty u32 prompt and continuation IDs")
    return ids + continuation, len(ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt-ids", required=True, type=Path)
    parser.add_argument("--greedy-log", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    ids, prompt_len = make_fixture(args.prompt_ids, args.greedy_log)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(ids, stream)
        stream.write("\n")
    sources = {str(p.resolve()): sha256(p) for p in (args.prompt_ids, args.greedy_log)}
    args.output.with_suffix(".sources.json").write_text(json.dumps({
        "sources": sources, "prompt_tokens": prompt_len, "total_tokens": len(ids),
        "fixture_sha256": sha256(args.output),
        "note": "IDs are model/tokenizer-specific; never reuse across models"
    }, indent=2) + "\n")
    print(f"{args.output}: {len(ids)} tokens; prompt boundary {prompt_len}; max depth for verify-8: {len(ids)-9}")


if __name__ == "__main__":
    main()
