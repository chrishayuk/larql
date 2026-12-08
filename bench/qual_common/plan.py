"""Build plans for the natural-baseline runner (`gwtemplate_baseline`, larql.gwtemplate.baseline-plan.v1).

The runner does natural inference only: no intervention, no capture of activations. It re-tokenises
every cell and refuses on any mismatch, so the plan built here is checked independently.
"""
import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer

SCHEMA = "larql.gwtemplate.baseline-plan.v1"


class Builder:
    def __init__(self, container, continuation_tokens, top_k):
        self.container = str(container)
        tok_path = Path(container) / "tokenizer.json"
        self.tok = Tokenizer.from_file(str(tok_path))
        self.tok_sha = "sha256:" + hashlib.sha256(tok_path.read_bytes()).hexdigest()
        self.cells, self.sets, self.skipped = [], {}, []
        self.continuation, self.top_k = continuation_tokens, top_k

    def first_token(self, answer):
        """First token of an answer as it continues a prompt (leading space)."""
        return self.tok.encode(" " + answer, add_special_tokens=False).ids[0]

    def _span(self, offsets, text, s0, s1):
        toks = [i for i, (a, b) in enumerate(offsets) if b > a and a < s1 and b > s0]
        if not toks:
            return None
        for i in toks:
            a, b = offsets[i]
            if not (a >= s0 or (a + 1 == s0 and text[a] == " ")) or b > s1:
                return None
        if offsets[toks[0]][0] > s0 or offsets[toks[-1]][1] != s1:
            return None
        return toks

    def add(self, cell_id, text, subject, relation, candidate_set, candidates, meta=None):
        """subject and relation are substrings of text (first occurrence). Returns False if skipped."""
        enc = self.tok.encode(text, add_special_tokens=True)
        spans = {}
        for role, piece in (("subject", subject), ("relation", relation)):
            s0 = text.find(piece)
            toks = self._span(enc.offsets, text, s0, s0 + len(piece)) if s0 >= 0 else None
            if toks is None:
                self.skipped.append((cell_id, f"{role} span does not align with tokens"))
                return False
            spans[role] = {"char": [s0, s0 + len(piece)], "text": piece, "tokens": toks}
        s, r, readout = spans["subject"]["tokens"], spans["relation"]["tokens"], len(enc.ids) - 1
        if not (s[-1] < r[0] or r[-1] < s[0]) or s[-1] >= readout or r[-1] >= readout:
            self.skipped.append((cell_id, "spans overlap or reach the readout"))
            return False
        ids = sorted(set(candidates))
        if self.sets.setdefault(candidate_set, ids) != ids:
            raise ValueError(f"candidate set {candidate_set} redefined")
        cell = {"id": cell_id, "text": text, "token_ids": enc.ids, "candidate_set": candidate_set,
                "subject": spans["subject"], "relation": spans["relation"], "readout": readout}
        if meta:
            cell["meta"] = meta
        self.cells.append(cell)
        return True

    def write(self, path, **extra):
        plan = {"schema": SCHEMA, "container": self.container, "tokenizer_sha256": self.tok_sha,
                "continuation_tokens": self.continuation, "top_k": self.top_k,
                "candidate_sets": self.sets, "cells": self.cells, **extra}
        body = json.dumps(plan, indent=1, ensure_ascii=False).encode()
        Path(path).write_bytes(body)
        return "sha256:" + hashlib.sha256(body).hexdigest()
