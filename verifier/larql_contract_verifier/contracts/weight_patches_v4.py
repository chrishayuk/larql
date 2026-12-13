"""`WEIGHT_PATCHES_V4`: does a compiled container hold what its `weight-patches/v4` ledger declares of a base container?

Written from `docs/verification/weight-patches-v4.md` (§7 is the requirements list), with the numerics of
`conformance/vlp-numerics/v1` and `v2` implemented in `vlp_numerics.py`. The oracle is the BASE container plus the ops
the compiled container's ledger records, recomputed here. No hash, count or result the engine wrote is ever used as an
expected value: each is only CHECKED against what this verifier computes or reads from the containers itself.

Two verdicts, kept apart (§7 step 7):

* **numerical satisfaction** (§7 step 3, with step 6): every element of every tensor the ledger names equals the BF16
  bits recomputed from the base and the ops (or, for an element target, the base and the deltas). Outside the ops'
  footprint, and inside it where the v2 selection leaves an element untouched, that means the base's own bits.
* **ledger integrity and provenance** (§7 steps 1, 2, 4, 5): the ledger is bound to this base, every op is admissible
  (bounds, disjoint columns, a known schema, profile and op), every digest and count it records agrees with the
  containers and with the recomputation, every other tensor and file is unchanged, and the re-derived representations
  name the compiled canonical payload.

A container is verified only when both are `satisfied`. The report says which half failed.

**Not established, and said so in the answer:** the operands' `origin` (the op digest of §3a covers its text, not
where the operands came from) and the content of a re-derived (quantised) representation: its digests are chained to
the compiled canonical payload, but it is not re-quantised here.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import struct
from fractions import Fraction
from pathlib import PurePosixPath

import numpy as np

from refcheck import container as C
from refcheck import numconv

from . import vlp_numerics as V
# How a container directory is read (and what this module has always exported from it).
from .container_files import (CONTAINER_FILES_READ, FILES_READ, LAYOUT_DIRECTORY, LAYOUT_HF_SNAPSHOT,  # noqa: F401
                              CannotEvaluate, ContainerFiles, Resolution, file_digests, hf_snapshot_blobs,
                              report_resolution, settle)

CONTRACT = "WEIGHT_PATCHES_V4"
STATEMENT = (
    "the compiled container is the base with exactly the edits its weight-patches/v4 ledger declares, recomputed "
    "independently from the base weights and the recorded operands (numerical satisfaction), and the ledger is bound "
    "to the base and consistent with both containers (ledger integrity and provenance)"
)
#: By contract id, as `cli.evaluate_ledger` looks a ledger contract's statement up.
STATEMENTS = {CONTRACT: STATEMENT}
LEDGER_SCHEMA_V4 = "weight-patches/v4"
NUMERICAL = "numerical_satisfaction"
LEDGER = "ledger_integrity_and_provenance"
OP_LOW_RANK = "low_rank_columns_weight"
OP_REMOVE = "structured_weight"
OP_FIELDS = {
    OP_LOW_RANK: {"op", "source", "tensor", "numerics", "rank", "a", "b", "columns", "origin", "digest",
                  "operands_sha256", "changed_elements"},
    OP_REMOVE: {"op", "source", "tensor", "numerics", "operand", "alpha", "columns", "origin", "digest",
                "operands_sha256", "changed_elements"},
}
#: What a ledger adds to an op when it records it; a `.vlp` op carries neither.
LEDGER_OP_FIELDS = {"operands_sha256", "changed_elements"}
OPERAND_KEYS = {OP_LOW_RANK: ("a", "b"), OP_REMOVE: ("u", "alpha")}
SOURCE_FIELDS = ("model", "index_sha256", "representation", "payload_sha256")
OPERATION_TARGET_FIELDS = {"object", "representation", "tensor", "dtype", "shape", "operations",
                           "base_tensor_sha256", "result_tensor_sha256", "changed_elements"}
ELEMENT_TARGET_FIELDS = {"object", "representation", "tensor", "dtype", "shape", "edits"}
EDIT_FIELDS = {"row", "col", "delta", "delta_bits", "old_bits", "new_bits", "encoding"}
RESULT_BITS = "result_bits"
DELTA_ENCODING = "delta"
#: §3b: all element targets of one ledger together list at most this many elements (inclusive)
MAX_PATCH_ELEMENTS = 2 ** 18
#: §3a: the first line of each op kind's digest text, and the fields after the source, in order
DIGEST_HEADER = {"low_rank_columns_weight": "structured_op/add_low_rank_columns/v2",
                 "structured_weight": "structured_op/remove_direction/v1"}
DIGEST_FIELDS = {"low_rank_columns_weight": ("tensor", "numerics", "rank", "columns", "a", "b"),
                 "structured_weight": ("tensor", "numerics", "alpha", "columns", "operand")}
DELTA_ROUNDING = "bf16-rne-of-exact-sum"
BF16 = "BF16"

# §5 bounds, each inclusive
MAX_STRUCTURED_RANK = 256
MAX_STRUCTURED_OPERAND_ELEMENTS = 2 ** 24
MAX_STRUCTURED_TENSOR_ELEMENTS = 2 ** 30
MAX_STRUCTURED_WORK = 2 ** 32

INDEX_FILE = "index.json"
#: §7 step 4: "every file outside the edited and re-derived segments is unchanged apart from index.json and the
#: ledger". Nothing else may differ. (The ledger's own path is added from `index.json`.)
FILES_THAT_MAY_CHANGE = (INDEX_FILE,)
#: §7 step 4: the representation compiler's record of what it produced; regenerated by every compile, holds no weights,
#: and is not an authority for anything checked here, so it may differ (or be absent) and is not judged.
NOT_JUDGED_FILES = ("candidate.json",)
#: index.json fields a compile may rewrite: the edited canonical representation's digests, a re-derived
#: representation's digests and its source digest, and the top-level pointer to the ledger.
CANONICAL_INDEX_FIELDS = ("payload_sha256", "segment_sha256")
DERIVED_INDEX_FIELDS = ("payload_sha256", "segment_sha256", "source_representation_digest")
LEDGER_POINTER = "weight_patches"
EMBEDDING_KIND = "embedding"
EMBED_TOKENS_SUFFIX = "embed_tokens"
OFFENDING_LIMIT = 10
SHA_HEX = 64
CHUNK = 1 << 20
BF16_FMT = (8, -126, 127)
NOT_CHECKED = "not_checked"
BAD_INPUT = (OSError, ValueError, KeyError, TypeError, IndexError, C.ContainerError)


class Half:
    """One verdict: what broke it (`offending`), what stopped it being evaluated (`reasons`), and what was measured."""

    def __init__(self, name: str):
        self.name = name
        self.offending: list[dict] = []
        self.reasons: list[str] = []
        self.measurements: list[dict] = []
        self.judged = False

    def violate(self, name: str, detail: str, count: int = 1) -> None:
        self.offending.append({"name": name, "violations": int(count), "detail": detail, "half": self.name})

    def cannot(self, reason: str) -> None:
        self.reasons.append(reason)

    def measure(self, name: str, value) -> None:
        self.measurements.append({"name": name, "value": str(value)})

    def violations(self) -> int:
        return sum(o["violations"] for o in self.offending)

    def status(self) -> str:
        if self.offending:
            return "violated"
        if self.reasons or not self.judged:
            return "could_not_evaluate"
        return "satisfied"

    def report(self) -> dict:
        off = sorted(self.offending, key=lambda o: -o["violations"])
        return {"status": self.status(), "violations": self.violations(), "offending": off[:OFFENDING_LIMIT],
                "offending_total": len(off), "reasons": list(self.reasons), "measurements": list(self.measurements)}


# ── reading ──────────────────────────────────────────────────────────────────


class DecimalFloat(float):
    """A JSON number with a fraction or exponent: the binary64 `json` would give, plus the text as written. The
    binary64 is already a rounded reading, and a `delta` is judged as the binary32 its decimal denotes (§3b).

    Only the text is kept. Nothing is computed from it here: every float of a ledger passes through this, whatever
    field it is in, and a number such as `1e99999999999999999999` must not cost anything, or raise, merely for
    being present."""

    def __new__(cls, text: str):
        value = super().__new__(cls, text)
        value.text = text
        return value


def strict_json(data: bytes, what: str, parse_float=float, parse_int=int):
    """JSON with no duplicate keys and no NaN/Infinity constants."""

    def pairs(items):
        d = {}
        for k, v in items:
            if k in d:
                raise ValueError(f"{what}: duplicate JSON key {k!r}")
            d[k] = v
        return d

    def const(name):
        raise ValueError(f"{what}: non-finite JSON constant {name}")

    return json.loads(data.decode("utf-8"), object_pairs_hook=pairs, parse_constant=const, parse_float=parse_float,
                      parse_int=parse_int)


def ledger_int(text: str):
    """An integer of a ledger. `-0` is the one integer spelling whose reading as a float is not its reading as an
    integer: a binary32 reader makes it −0. It is kept with its text, as a float is; every other integer is an
    integer. (A field that must be an integer therefore refuses `-0`, as a reader of unsigned integers does.)"""
    return DecimalFloat(text) if text == NEGATIVE_ZERO_INTEGER else int(text)


NEGATIVE_ZERO_INTEGER = "-0"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def container_digest(files: dict[str, tuple[int, str]]) -> str:
    """The package's container digest (`checkpoint.container_sha256`): sorted `<path>\\0<size>\\0<sha256>\\n` lines."""
    lines = sorted(f"{rel}\0{size}\0{sha}\n" for rel, (size, sha) in files.items())
    return hashlib.sha256("".join(lines).encode()).hexdigest()


class Store:
    """A container as this contract reads it: `index.json`'s representations, each segment's tensor table, and the
    graph objects' kinds and tensor prefixes.

    It applies the generic MUST-reject rules of `refcheck.container` (index version, required representation fields,
    `<object>@<encoding>` keys, objects present in the graph, BF16 or the exact Q8_0 codec only) to every
    representation, and that module's own segment parser and digest check (framing, contiguity, lengths, counts, unique
    names, both digests) on demand, through `seg`, only to the segments this contract parses: the edited and
    re-derived ones (§7 step 4). It does not apply that reader's Qwen3-0.6B profile rules that are not about framing,
    such as exactly one source binding per graph object, which Gemma 3's vision objects do not meet.

    Every byte it reads comes from `files`, the descriptors `file_digests` hashed, never from opening a name again."""

    def __init__(self, root: str, files: ContainerFiles):
        root = os.path.abspath(root)
        self.root, self.files = root, files
        index = C._strict_json(files.read(INDEX_FILE, INDEX_FILE), INDEX_FILE)
        if not isinstance(index, dict) or not is_int(index.get("version")) or index["version"] != C.INDEX_VERSION:
            raise C.ContainerError(f"index.json version is not {C.INDEX_VERSION}")
        for refused in ("moe_manifest", "auxiliary_references"):
            if refused in index:
                raise C.ContainerError(f"index.json has {refused}, outside what this contract reads")
        if "system_graph" not in index:
            raise C.ContainerError("index.json has no system_graph")
        C._safe_relpath(root, index["system_graph"], "index.system_graph")
        graph = C._strict_json(files.read(index["system_graph"], "system graph"), "system graph")
        if not isinstance(graph, dict) or graph.get("schema") != C.GRAPH_SCHEMA or not isinstance(graph.get("objects"), list):
            raise C.ContainerError(f"system_graph.json is not a schema {C.GRAPH_SCHEMA} graph with objects")
        self.objects: dict[str, tuple[str, list[str]]] = {}
        for o in graph["objects"]:
            if not isinstance(o, dict) or not isinstance(o.get("id"), str) or o["id"] in self.objects:
                raise C.ContainerError("a graph object has no id, or a duplicate one")
            bindings = o.get("source_bindings") if isinstance(o.get("source_bindings"), list) else []
            prefixes = [b["tensor_prefix"] for b in bindings if isinstance(b, dict) and isinstance(b.get("tensor_prefix"), str)]
            self.objects[o["id"]] = (str(o.get("kind")), prefixes)
        reps = index.get("representations")
        if not isinstance(reps, dict) or not reps:
            raise C.ContainerError("index.json has no representations")
        self.reps, self.segments = reps, {}
        for rid, e in reps.items():
            if not isinstance(e, dict):
                raise C.ContainerError(f"representation {rid!r} is not an object")
            for k, ty in C._REP_REQUIRED.items():
                if not isinstance(e.get(k), ty) or (ty is int and not is_int(e.get(k))):
                    raise C.ContainerError(f"representation {rid!r}: field {k!r} missing or of the wrong type")
            if e["object"] not in self.objects or rid != f"{e['object']}@{e['encoding']}":
                raise C.ContainerError(f"representation {rid!r} does not name a graph object as <object>@<encoding>")
            if e["encoding"] not in (C.BF16, C.Q8_0):
                raise C.ContainerError(f"representation {rid!r}: unsupported encoding {e['encoding']!r}")
            if ("codec" in e or e["encoding"] == C.Q8_0) and (e.get("codec") != C.CODEC_Q8_0
                                                               or not C._codec_types_ok(e.get("codec"))):
                raise C.ContainerError(f"representation {rid!r}: codec is not exactly the Q8_0 identity")
            C._safe_relpath(root, e["segment"], f"representation {rid} segment")

    def seg(self, rid: str) -> C.Segment:
        """Parse and verify one representation's segment, on demand. §7 step 4: only the edited and re-derived
        segments are parsed, and their tables must be unambiguous (a duplicate tensor name is refused); a segment
        that is neither is judged as a whole file and never parsed."""
        if rid not in self.segments:
            e = self.reps[rid]
            what = f"representation {rid} segment"
            # refcheck's reader takes a path: it is given the descriptor's own name, not the file's.
            seg = C._parse_segment(rid, self.files.fd_path(e["segment"], what), e, [])
            if e["encoding"] == C.BF16 and any(t.dtype != C.BF16 for t in seg.tensors):
                raise C.ContainerError(f"segment {rid}: a BF16 representation holds a non-BF16 tensor")
            self.files.fd_path(e["segment"], what)  # rewound for the digest check's own read
            C._verify_digests(seg, e)
            self.segments[rid] = seg
        return self.segments[rid]

    def read(self, rid: str, name: str) -> bytes:
        seg = self.seg(rid)
        e = seg.by_name[name]
        return self.files.pread(self.reps[rid]["segment"], seg.payload_start + e.offset, e.len, f"{rid}/{name}")

    def header(self, rid: str) -> bytes:
        """A segment's length prefix and header, the bytes before its payload."""
        return self.files.pread(self.reps[rid]["segment"], 0, self.seg(rid).payload_start, f"segment {rid}")


def tensor_bits(c: Store, rep_id: str, name: str) -> tuple[np.ndarray, bytes, tuple]:
    raw = c.read(rep_id, name)
    return np.frombuffer(raw, dtype="<u2").astype(np.uint16), raw, c.seg(rep_id).by_name[name].shape


def position(index: int, cols: int) -> str:
    return f"({index // cols}, {index % cols})"


def is_sha(v) -> bool:
    return isinstance(v, str) and len(v) == SHA_HEX and all(c in "0123456789abcdef" for c in v)


def is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


# ── the op digest (§3a) ───────────────────────────────────────────────────────


def op_digest(op: dict) -> str:
    """§3a: SHA-256 of the op's canonical text, every line ending in a newline. Raises ValueError if a field cannot be
    rendered as §3a states (a malformed op)."""
    kind = op.get("op")
    source = op.get("source")
    if kind not in DIGEST_HEADER or not isinstance(source, dict):
        raise ValueError("the op has no digestible kind or source")
    lines = [DIGEST_HEADER[kind]]
    for f in SOURCE_FIELDS:
        if not isinstance(source.get(f), str):
            raise ValueError(f"source.{f} is not a string")
        lines.append(f"{f}={source[f]}")
    for f in DIGEST_FIELDS[kind]:
        v = op.get(f)
        if f == "columns":
            if not isinstance(v, list) or not all(is_int(c) for c in v):
                raise ValueError("columns are not integers")
            text = ",".join(str(c) for c in v)
        elif f in ("a", "b", "operand"):
            if not isinstance(v, list) or not all(isinstance(h, str) for h in v):
                raise ValueError(f"{f} is not a list of strings")
            text = ",".join(v)
        elif f == "rank":
            if not is_int(v):
                raise ValueError("rank is not an integer")
            text = str(v)
        else:
            if not isinstance(v, str):
                raise ValueError(f"{f} is not a string")
            text = v
        lines.append(f"{f}={text}")
    origin = op.get("origin")
    if origin is not None and not isinstance(origin, str):
        raise ValueError("origin is not a string")
    lines.append("origin=" + ("-" if origin is None else "+" + origin))
    return hashlib.sha256("".join(line + "\n" for line in lines).encode("utf-8")).hexdigest()


# ── element targets (deltas): `bf16-rne-of-exact-sum` ─────────────────────────


def bf16_value(bits: int) -> Fraction:
    (x,) = struct.unpack("<f", struct.pack("<I", bits << 16))
    return Fraction(x)


def f32_value(bits: int) -> Fraction:
    (x,) = struct.unpack("<f", struct.pack("<I", bits))
    return Fraction(x)


#: A JSON number: sign, integer digits, fraction digits, exponent.
JSON_FLOAT = re.compile(r"(-?)(\d+)(?:\.(\d+))?(?:[eE]([+-]?\d+))?")
F32_SIGN_BIT = 0x80000000
#: A decimal whose first significant digit is at or above 10^39 is beyond binary32 (2^128 < 3.5e38), and one below
#: 10^-47 is under half the smallest binary32 subnormal (2^-150 > 7e-46) and reads as zero. Deciding those from the
#: position of that digit keeps a nine-character number from becoming an instruction to build a million-digit
#: integer.
BINARY32_OVERFLOW_DECIMAL_EXPONENT = 39
BINARY32_ZERO_DECIMAL_EXPONENT = -47
#: An exponent with more significant digits than this is past both thresholds whatever the digits before it: no
#: number that fits in memory has 10^18 digits to offset it. One with fewer is converted, which is cheap.
EXPONENT_DIGITS_READ = 18
#: Significant digits converted exactly. Every binary32, and every midpoint of two neighbours, is a multiple of 2^-150
#: below 2^129 and so has at most 113 significant decimal digits. A decimal with more digits than are kept here and a
#: nonzero remainder lies strictly between two neighbouring kept-length decimals, on the same side of every such
#: value as any other number between them, so the remainder is replaced by one nonzero digit and the rounding is
#: unchanged. This bounds the work for a number of any length.
SIGNIFICANT_DIGITS_KEPT = 800
STICKY_DIGIT = "1"
WRITTEN_SHOWN = 40


def written(delta) -> str:
    """A `delta` as the ledger wrote it, shortened for a message."""
    text = getattr(delta, "text", None) or repr(delta)
    return text if len(text) <= WRITTEN_SHOWN else f"{text[:WRITTEN_SHOWN]}… ({len(text)} characters)"


def delta_as_binary32(delta) -> tuple[Fraction | None, bool]:
    """What a binary32 reader makes of a ledger's `delta`: `(value, negative)`. The value is its decimal read exactly
    and rounded once to binary32, ties to even, or `None` when it is beyond binary32. `negative` is the sign as
    written, which is the sign of the reading even when the value is zero (`-0.0`, `-0`, or a negative number too
    small for binary32). A writer prints a binary32 in the fewest digits that read back to it (`0.1` for
    0x3dcccccd), so the decimal is not the binary32's own value and is not compared as one.

    No number raises here and none costs more than its length: the digits are never converted whole."""
    text = getattr(delta, "text", None)
    if text is None:  # written as an integer (`json` has already bounded its length)
        negative, exact = delta < 0, Fraction(delta)
    else:
        m = JSON_FLOAT.fullmatch(text)
        if m is None:
            raise ValueError(f"{text[:WRITTEN_SHOWN]!r} is not a JSON number")
        sign, whole, fraction, exponent = m.group(1), m.group(2), m.group(3) or "", m.group(4) or "0"
        negative = sign == "-"
        digits = whole + fraction
        significant = digits.lstrip("0")
        if not significant:
            return Fraction(0), negative
        exponent_negative = exponent.startswith("-")
        exponent_digits = exponent.lstrip("+-").lstrip("0")
        if len(exponent_digits) > EXPONENT_DIGITS_READ:
            return (Fraction(0) if exponent_negative else None), negative
        exp = int(exponent_digits or "0") * (-1 if exponent_negative else 1)
        # the power of ten of the first significant digit
        adjusted = exp + len(whole) - (len(digits) - len(significant)) - 1
        if adjusted >= BINARY32_OVERFLOW_DECIMAL_EXPONENT:
            return None, negative
        if adjusted < BINARY32_ZERO_DECIMAL_EXPONENT:
            return Fraction(0), negative
        body = significant.rstrip("0")
        if len(body) > SIGNIFICANT_DIGITS_KEPT:
            body = body[:SIGNIFICANT_DIGITS_KEPT] + STICKY_DIGIT
        exact = Fraction(int(body)) * Fraction(10) ** (adjusted - (len(body) - 1))
        if negative:
            exact = -exact
    try:
        return numconv.round_nearest_even(exact, numconv.BINARY32), negative
    except numconv.Overflow:
        return None, negative


def delta_reads_as(delta, delta_bits: int) -> bool:
    """Whether `delta`, read as a binary32, is exactly the finite binary32 `delta_bits`: the same value, and for a
    zero the same sign. The sign of a zero is part of the delta: −0 + −0 is −0 (§3b)."""
    value, negative = delta_as_binary32(delta)
    if value is None or value != f32_value(delta_bits):
        return False
    return value != 0 or negative == bool(delta_bits & F32_SIGN_BIT)


def read_patch_removals(data: bytes) -> dict[str, list]:
    """The `remove_direction` ops of the `.vlp` whose bytes are `data`, by tensor, in file order. They are what a v4
    ledger does not carry (§3b): a tensor edited only by removals is recorded by its result bits, with the op's digest
    in `origins`. Ops of other kinds are not read from the patch: a low-rank op is in the ledger and a delta is its own
    edits. The bytes are the caller's one read of the file, the same bytes its digest is taken over."""
    patch = strict_json(data, "the patch")
    operations = patch.get("operations") if isinstance(patch, dict) else None
    if not isinstance(operations, list):
        raise CannotEvaluate("the patch has no operations list")
    by_tensor: dict = {}
    for op in operations:
        if isinstance(op, dict) and op.get("op") == OP_REMOVE:
            # One that names no tensor cannot be placed; it is kept, to be reported, not dropped.
            tensor = op.get("tensor")
            by_tensor.setdefault(tensor if isinstance(tensor, str) else UNPLACED, []).append(op)
    return by_tensor


#: The key `read_patch_removals` files a removal under when it names no tensor.
UNPLACED = None


def exact_sum_to_bf16(old_bits: int, delta_bits: int) -> int:
    """BF16 RNE of the exact sum of a BF16 and a binary32, once (no intermediate format). Zero signs follow IEEE-754
    addition: two zeros keep a negative sign only if both are negative, any other exact zero is +0, and a nonzero sum
    that rounds to zero keeps its own sign. Raises `numconv.Overflow`."""
    old, delta = bf16_value(old_bits), f32_value(delta_bits)
    exact = old + delta
    if exact == 0:
        both_zero = old == 0 and delta == 0
        negative = both_zero and bool(old_bits & 0x8000) and bool(delta_bits & 0x80000000)
        return 0x8000 if negative else 0
    rounded = numconv.round_nearest_even(exact, BF16_FMT)  # raises Overflow at 2^128
    if rounded == 0:
        return 0x8000 if exact < 0 else 0
    # `rounded` is a BF16 value, so it is exactly a binary64 and the encoder below does not round it again
    bits, over = V.f64_to_bf16(np.array([float(rounded)], dtype=np.float64))
    assert not over[0]
    return int(bits[0])


# ── the judgement ────────────────────────────────────────────────────────────


class Judge:
    #: The one ledger schema this judge reads. `weight_patches_v2v3.py` holds the same judgement to another schema
    #: and to that schema's form; everything stated differently there is one of these attributes or a method it
    #: overrides. The v2/v3 change corrected three inputs on this route too (weight-patches-v2-v3.md §13).
    SCHEMA = LEDGER_SCHEMA_V4
    RECOMPUTED_FROM = ("the base container's weights and the operands the compiled container's ledger records; "
                       "the ledger's hashes and counts are checked, never used as expected values")
    RECOMPUTED_FROM_PATCH = ("; for a tensor the ledger records only by result bits, the remove_direction ops of "
                             "the patch given, each held to the ledger's origins")

    def __init__(self, base: str, container: str):
        self.base_root, self.new_root = base, container
        #: `remove_direction` ops of the `.vlp` the caller supplied, by tensor; `None` when no patch was given.
        self.patch_ops: dict[str, list] | None = None
        #: The bytes of that `.vlp`, read once by the caller.
        self.patch: bytes | None = None
        #: Why the patch given could not be read as one, if it could not. The ledger is then judged without it.
        self.patch_problem: str | None = None
        self.recomputed_from_patch = 0
        self.L, self.N = Half(LEDGER), Half(NUMERICAL)
        self.engine: dict = {}
        self.digests_checked = 0
        self.patch_elements = 0
        self.not_established = ["the operands' origin (§3a covers the origin's text, not where the operands came from)",
                                "candidate.json (regenerated by every compile, not an authority: §7 step 4)",
                                "the content of re-derived (quantised) representations: digests are chained, the "
                                "tensors are not re-quantised"]

    # -- top level --------------------------------------------------------------
    def run(self) -> None:
        V.check_platform()
        self.base_files = file_digests(self.base_root)
        self.check_base()
        self.new_files = file_digests(self.new_root)
        try:
            self.bc = Store(self.base_root, self.base_files)
            self.nc = Store(self.new_root, self.new_files)
        except C.ContainerError as e:
            raise CannotEvaluate(f"a container fails the validating reader: {e}") from None
        new_index = strict_json(self.new_files.read(INDEX_FILE, INDEX_FILE), INDEX_FILE)
        self.base_index = strict_json(self.base_files.read(INDEX_FILE, INDEX_FILE), INDEX_FILE)
        self.new_index = new_index
        rel = new_index.get(LEDGER_POINTER)
        if not isinstance(rel, str):
            raise CannotEvaluate("the compiled container's index.json names no weight-patch ledger")
        C._safe_relpath(self.new_root, rel, "index.weight_patches")
        self.ledger_rel = rel
        ledger_bytes = self.new_files.read(rel, "the ledger")
        self.engine["ledger_sha256"] = hashlib.sha256(ledger_bytes).hexdigest()
        try:
            ledger = strict_json(ledger_bytes, "the ledger", parse_float=DecimalFloat, parse_int=ledger_int)
        except ValueError as e:
            self.L.violate("ledger", f"the ledger is not valid JSON: {e}")
            self.N.cannot("the ledger cannot be read, so there are no ops to reconstruct")
            return
        if not isinstance(ledger, dict):
            self.L.violate("ledger", "the ledger is not a JSON object")
            self.N.cannot("the ledger cannot be read, so there are no ops to reconstruct")
            return
        schema = ledger.get("schema")
        self.engine.update(schema=schema, writer=ledger.get("writer"), rounding=ledger.get("rounding"))
        if schema != self.SCHEMA:
            ledger_reason, numerical_reason = self.schema_refusal(schema)
            self.L.cannot(ledger_reason)
            self.N.cannot(numerical_reason)
            return
        self.ledger = ledger
        self.L.judged = True
        if self.patch is not None:
            # A patch that cannot be read takes nothing away from what the ledger alone establishes: the ledger is
            # judged as if none were given, and the numerical half says why it is not complete.
            try:
                self.patch_ops = self.read_patch(self.patch)
            except RecursionError:
                self.patch_problem = "the patch given cannot be used: it is nested more deeply than this reader follows"
            except (CannotEvaluate, ValueError) as e:
                self.patch_problem = f"the patch given cannot be used: {e}"
        try:
            self.judge()
        finally:
            if self.patch_problem is not None:
                self.N.cannot(self.patch_problem)

    def check_base(self) -> None:
        """Refuse a base this contract does not judge, from its files as they were hashed. Every base is judged here;
        `weight_patches_v2v3.py` refuses a compiled edit."""

    def schema_refusal(self, schema) -> tuple[str, str]:
        """Why a ledger of another schema is not judged: the ledger half's reason, and the numerical half's."""
        return (f"unknown ledger schema {schema!r}: this contract judges {LEDGER_SCHEMA_V4!r} only (§7 step 5)",
                "the ledger is not a v4 ledger, so its ops are not reconstructed")

    def read_patch(self, data: bytes) -> dict:
        """The ops of the patch given that this judge reads, by tensor. For v4: its `remove_direction` ops only."""
        return read_patch_removals(data)

    def check_form(self, targets) -> None:
        """The ledger must be of the form its schema is written for (§2)."""
        if not any(isinstance(t, dict) and "operations" in t for t in targets):
            self.L.violate("targets", "a v4 ledger is written only when at least one target is an operation target (§2)")

    def judge(self) -> None:
        L, N = self.L, self.N
        lg = self.ledger
        self.base_index_sha = self.base_files[INDEX_FILE][1]
        targets = lg.get("targets")
        if not isinstance(targets, list) or not targets:
            L.violate("targets", "the ledger has no targets")
            N.cannot("the ledger has no targets")
            return
        reps = {t.get("representation") for t in targets if isinstance(t, dict)}
        if len(reps) != 1 or any(not isinstance(t, dict) for t in targets):
            L.cannot(f"targets name {len(reps)} representations; this contract judges one edited canonical "
                     "representation per ledger (the ledger's source names one canonical payload)")
            N.cannot("more than one edited representation")
            return
        (self.rep,) = reps
        if self.rep not in self.bc.reps or self.bc.reps[self.rep].get("compiled_from") \
                or self.bc.reps[self.rep]["encoding"] != BF16:
            L.violate("targets", f"representation {self.rep!r} is not a canonical BF16 representation of the base")
            N.cannot("the edited representation is not in the base")
            return
        if self.rep not in self.nc.reps:
            L.violate("targets", f"representation {self.rep!r} is absent from the compiled container")
            N.cannot("the edited representation is absent from the compiled container")
            return
        self.derived = sorted(r for r, e in self.bc.reps.items() if e.get("compiled_from") == self.rep)
        self.parse_judged_segments()
        self.stale = not self.check_source()
        if self.stale:
            N.cannot("the ledger is bound to another base (§7 step 5: a stale binding is refused), so its ops are not "
                     "recomputed against this one")
        plans = [self.plan_target(i, t) for i, t in enumerate(targets)]
        self.check_form(targets)
        self.check_work(plans)
        self.check_patch_elements(plans)
        self.check_patch_removals_placed()
        for plan in plans:
            if plan is not None:
                self.compute_target(plan)
        self.check_rest(plans)
        self.check_result_digests()
        L.measure("targets", len(targets))
        L.measure("operations", sum(len(p["ops"]) for p in plans if p and p["kind"] == "operations"))
        L.measure("op digests recomputed and intact (§3a)", self.digests_checked)
        listed = set(lg.get("origins") or [])
        digests = [op.get("digest") for p in plans if p and p["kind"] == "operations" for op in p["raw_ops"]]
        L.measure("op digests listed in origins (informational: origins is not defined by v4)",
                  f"{sum(d in listed for d in digests)}/{len(digests)}")

    def parse_judged_segments(self) -> None:
        """Parse and verify the edited and re-derived segments of both containers (a failure is `could_not_evaluate`).
        Every other segment is held as a whole file: its bytes must hash to its own index entry's segment_sha256 in
        each container (otherwise the container is not intact), and check_files compares it with the base's file."""
        judged = {self.rep} | set(self.derived) | {r for r, e in self.nc.reps.items() if e.get("compiled_from") == self.rep}
        try:
            for store in (self.bc, self.nc):
                for rid in sorted(judged & set(store.reps)):
                    store.seg(rid)
        except C.ContainerError as e:
            raise CannotEvaluate(f"an edited or re-derived segment fails the validating reader: {e}") from None
        untouched = 0
        for store, files in ((self.bc, self.base_files), (self.nc, self.new_files)):
            for rid, e in store.reps.items():
                if rid in judged:
                    continue
                rel = "/".join(PurePosixPath(e["segment"]).parts)
                if rel not in files or files[rel][1] != e["segment_sha256"]:
                    raise CannotEvaluate(f"segment {rid}: the file does not hash to its index entry's segment_sha256")
                untouched += store is self.bc
        self.L.measure("untouched segments judged as whole files (byte-identical; internal structure not validated)", untouched)

    # -- §7 step 1: the source --------------------------------------------------
    def check_source(self) -> bool:
        L, src = self.L, self.ledger.get("source")
        if not isinstance(src, dict):
            L.violate("source", "the ledger has no source object")
            return False
        ok = True
        if src.get("index_sha256") != self.base_index_sha:
            L.violate("source.index_sha256", f"{str(src.get('index_sha256'))[:12]} is not the base's index.json "
                                             f"({self.base_index_sha[:12]}): bound to another base")
            ok = False
        if src.get("model") != self.base_index.get("model"):
            L.violate("source.model", f"{src.get('model')!r} is not the base's model {self.base_index.get('model')!r}")
            ok = False
        canon, entry = canonical_object(src), self.bc.reps[self.rep]
        for field in CANONICAL_INDEX_FIELDS:
            if canon.get(field) != entry[field]:
                L.violate(f"source.canonical.{field}", f"is not the base's {self.rep} {field}")
                ok = False
        derived = src.get("derived")
        if not isinstance(derived, list):
            L.violate("source.derived", "is not a list")
            return False
        named = [d.get("representation") if isinstance(d, dict) else None for d in derived]
        if sorted(n for n in named if isinstance(n, str)) != self.derived or len(named) != len(self.derived):
            L.violate("source.derived", f"names {named}, the base re-derives {self.derived} from {self.rep}")
            ok = False
        for d in derived:
            rid = d.get("representation") if isinstance(d, dict) else None
            if rid in self.bc.reps:
                be = self.bc.reps[rid]
                for field in ("encoding", "payload_sha256", "segment_sha256", "encoder"):
                    if d.get(field) != be.get(field):
                        L.violate(f"source.derived[{rid}].{field}", "differs from the base's index.json")
                        ok = False
        return ok

    # -- §7 steps 2 and 5: each target and op, before any arithmetic ------------------
    def plan_target(self, i: int, t: dict):
        L, N = self.L, self.N
        name = t.get("tensor")
        label = f"targets[{i}] {name}"
        if not isinstance(name, str):
            L.violate(label, "the target names no tensor")
            # Nothing to reconstruct it on: the numerical half cannot say the declared edits were made.
            N.cannot(f"{label}: the target names no tensor, so its edits are not reconstructed")
            return None
        has_ops, has_edits = "operations" in t, "edits" in t
        if has_ops == has_edits:
            L.violate(label, "a target must have exactly one of `operations` and `edits` (§3)")
            N.cannot(f"{label}: malformed target")
            return None
        allowed = OPERATION_TARGET_FIELDS if has_ops else ELEMENT_TARGET_FIELDS
        extra = set(t) - allowed
        if extra:
            L.violate(label, f"fields {sorted(extra)} do not belong on an {'operation' if has_ops else 'element'} "
                             "target (§3)")
            N.cannot(f"{label}: malformed target")
            return None
        bseg, nseg = self.bc.seg(self.rep), self.nc.seg(self.rep)
        if name not in bseg.by_name:
            L.violate(label, f"the base's {self.rep} has no tensor {name!r}")
            N.cannot(f"{label}: the tensor is not in the base")
            return None
        if name not in nseg.by_name:
            L.violate(label, "the compiled container has no such tensor")
            N.violate(label, "the edited tensor is absent from the compiled container")
            return None
        bshape = bseg.by_name[name].shape
        if t.get("object") != self.bc.reps[self.rep]["object"] or t.get("dtype") != BF16 \
                or t.get("shape") != list(bshape) or nseg.by_name[name].shape != bshape \
                or bseg.by_name[name].dtype != BF16 or len(bshape) != 2:
            L.violate(label, f"object/dtype/shape {t.get('object')!r}/{t.get('dtype')!r}/{t.get('shape')} do not "
                             f"match the base's {self.bc.reps[self.rep]['object']!r}/BF16/{list(bshape)} matrix, or "
                             "the compiled tensor's shape")
            N.cannot(f"{label}: the target does not describe the tensor")
            return None
        plan = {"label": label, "tensor": name, "shape": bshape, "target": t, "ops": [], "raw_ops": [],
                "kind": "operations" if has_ops else "edits", "refused": False}
        return self.plan_operations(plan) if has_ops else self.plan_edits(plan)

    def tensor_role(self, name: str):
        kind, prefixes = self.bc.objects[self.bc.reps[self.rep]["object"]]
        if kind == EMBEDDING_KIND or name.split(".")[-2:-1] == [EMBED_TOKENS_SUFFIX] \
                or any(p.endswith(EMBED_TOKENS_SUFFIX) for p in prefixes):
            return V.EMBED_TOKENS_ROLE
        return None

    def plan_operations(self, plan: dict) -> dict:
        L, N = self.L, self.N
        t, label, shape = plan["target"], plan["label"], plan["shape"]
        ops = t.get("operations")
        if not isinstance(ops, list) or not ops:
            L.violate(label, "an operation target with no operations")
            N.cannot(f"{label}: no operations")
            plan["refused"] = True
            return plan
        plan["raw_ops"] = [op for op in ops if isinstance(op, dict)]
        kinds = [op.get("op") if isinstance(op, dict) else None for op in ops]
        if all(k in OP_FIELDS for k in kinds) and OP_LOW_RANK not in kinds:
            L.violate(label, "an operation target without an add_low_rank_columns op must be an element target (§2)")
        for field in ("base_tensor_sha256", "result_tensor_sha256"):
            if not is_sha(t.get(field)):
                L.violate(label, f"{field} is not a SHA-256")
        if not is_int(t.get("changed_elements")) or t["changed_elements"] < 0:
            L.violate(label, "changed_elements is not a non-negative integer")
        rows, cols = shape
        if rows * cols > MAX_STRUCTURED_TENSOR_ELEMENTS:
            L.violate(label, f"{rows}x{cols} exceeds MAX_STRUCTURED_TENSOR_ELEMENTS {MAX_STRUCTURED_TENSOR_ELEMENTS}")
            plan["refused"] = True
        source = {"model": self.ledger["source"].get("model") if isinstance(self.ledger.get("source"), dict) else None,
                  "index_sha256": self.base_index_sha, "representation": self.rep,
                  "payload_sha256": self.bc.reps[self.rep]["payload_sha256"]}
        footprint: dict[int, int] = {}
        for j, op in enumerate(ops):
            where = f"{label} op {j}"
            parsed = self.plan_op(where, op, plan["tensor"], shape, source)
            if parsed is None:
                plan["refused"] = True
                continue
            for c in parsed.columns:
                if c in footprint:
                    L.violate(where, f"column {c} is also written by op {footprint[c]}: the ops of one target must "
                                     "have pairwise disjoint columns (§4)")
                    plan["refused"] = True
                    break
            for c in parsed.columns:
                footprint.setdefault(c, j)
            plan["ops"].append((j, op, parsed))
        if plan["refused"]:
            N.cannot(f"{label}: an op is refused (see the ledger half), so the tensor is not reconstructed")
        return plan

    def plan_op(self, where: str, op, tensor: str, shape, source: dict, from_patch: bool = False):
        """`from_patch`: the op is read from a `.vlp`, not from the ledger, so it carries no `operands_sha256` and no
        `changed_elements`. Every other check is the same."""
        L = self.L
        if not isinstance(op, dict):
            L.violate(where, "the op is not an object")
            return None
        kind = op.get("op")
        if kind not in OP_FIELDS:
            L.cannot(f"{where}: op {kind!r} is not one this contract supports ({sorted(OP_FIELDS)})")
            return None
        extra = set(op) - (OP_FIELDS[kind] - LEDGER_OP_FIELDS if from_patch else OP_FIELDS[kind])
        if extra:
            L.cannot(f"{where}: unsupported op fields {sorted(extra)}")
            return None
        if op.get("tensor") != tensor:
            L.violate(where, f"the op names tensor {op.get('tensor')!r}, the target {tensor!r}")
            return None
        if op.get("source") != source:
            got = op.get("source") if isinstance(op.get("source"), dict) else {}
            fields = [f for f in SOURCE_FIELDS if got.get(f) != source[f]] or ["fields"]
            L.violate(where, f"stale or foreign source binding ({', '.join(fields)}): the op is not bound to this base")
            return None
        if op.get("numerics") not in V.PROFILES:
            L.cannot(f"{where}: numerics profile {op.get('numerics')!r} is not one this contract implements")
            return None
        # §5 bounds, before any parsing of operand values or arithmetic
        if kind == OP_LOW_RANK:
            rank = op.get("rank")
            if is_int(rank) and rank > MAX_STRUCTURED_RANK:
                L.violate(where, f"rank {rank} exceeds MAX_STRUCTURED_RANK {MAX_STRUCTURED_RANK} (§5)")
                return None
            n = (len(op["a"]) if isinstance(op.get("a"), list) else 0) + \
                (len(op["b"]) if isinstance(op.get("b"), list) else 0)
        else:
            n = (len(op["operand"]) if isinstance(op.get("operand"), list) else 0) + 1
        if n > MAX_STRUCTURED_OPERAND_ELEMENTS:
            L.violate(where, f"{n} operand elements exceed MAX_STRUCTURED_OPERAND_ELEMENTS "
                             f"{MAX_STRUCTURED_OPERAND_ELEMENTS} (§5)")
            return None
        try:
            intact = op_digest(op) == op.get("digest")
        except ValueError as e:
            L.violate(where, f"malformed op: {e}")
            return None
        if not intact:
            L.violate(where, "digest is not intact: the op's fields do not hash to its recorded digest (§3a)")
            return None
        self.digests_checked += 1
        try:
            parsed = V.LowRank(op, shape) if kind == OP_LOW_RANK else V.RemoveDirection(op, shape, u_key="operand")
        except V.Refusal as e:
            L.violate(where, f"the op must be refused: {e.code} ({e.detail})")
            return None
        parsed.kind = kind
        if from_patch:
            return parsed
        recorded = op.get("operands_sha256")
        keys = OPERAND_KEYS[kind]
        sound = True
        if not isinstance(recorded, dict) or set(recorded) != set(keys):
            L.violate(where, f"operands_sha256 must have exactly the keys {list(keys)}")
            sound = False
        else:
            for key, data in parsed.operand_digests().items():
                if recorded[key] != hashlib.sha256(data).hexdigest():
                    L.violate(where, f"operands_sha256.{key} does not match the op's {key}")
                    sound = False
        if not is_int(op.get("changed_elements")) or op["changed_elements"] < 0:
            L.violate(where, "changed_elements is not a non-negative integer")
        # §7a: an operand digest that contradicts the operands leaves nothing trustworthy to recompute
        return parsed if sound else None

    def plan_edits(self, plan: dict) -> dict:
        L, N = self.L, self.N
        edits, label = plan["target"].get("edits"), plan["label"]
        rows, cols = plan["shape"]
        if not isinstance(edits, list) or not edits:
            L.violate(label, "an element target with no edits")
            N.cannot(f"{label}: no edits")
            plan["refused"] = True
            return plan
        self.patch_elements += len(edits)
        seen, parsed = set(), []
        for k, e in enumerate(edits):
            where = f"{label} edit {k}"
            if not isinstance(e, dict) or set(e) - EDIT_FIELDS or not all(
                    is_int(e.get(f)) for f in ("row", "col", "old_bits", "new_bits", "delta_bits")) \
                    or not isinstance(e.get("delta"), (int, float)) or isinstance(e.get("delta"), bool):
                L.violate(where, "malformed edit")
                plan["refused"] = True
                continue
            if not (0 <= e["row"] < rows and 0 <= e["col"] < cols) or not (0 <= e["old_bits"] < 1 << 16) \
                    or not (0 <= e["new_bits"] < 1 << 16) or not (0 <= e["delta_bits"] < 1 << 32):
                L.violate(where, "an edit outside the tensor, or bits out of range")
                plan["refused"] = True
                continue
            if (e["row"], e["col"]) in seen:
                L.violate(where, f"element ({e['row']}, {e['col']}) is edited twice")
                plan["refused"] = True
                continue
            seen.add((e["row"], e["col"]))
            enc = e.get("encoding")
            if enc not in (None, DELTA_ENCODING, RESULT_BITS):
                L.cannot(f"{where}: unknown edit encoding {enc!r}")
                plan["refused"] = True
                continue
            parsed.append(e)
        plan["edits"] = parsed
        if plan["refused"]:
            N.cannot(f"{label}: a malformed edit (see the ledger half), so the tensor is not reconstructed")
            return plan
        if self.patch_ops is not None and any(e.get("encoding") == RESULT_BITS for e in parsed):
            self.plan_patch_removals(plan)
        return plan

    def plan_patch_removals(self, plan: dict) -> None:
        """A result-bits element target, with the patch in hand: admit the patch's `remove_direction` ops on this
        tensor exactly as a ledger's ops are admitted (§5, §3a), and require each to be one this compile was assembled
        from (its digest among the ledger's `origins`). The ops then make the tensor recomputable (§3b)."""
        L, N = self.L, self.N
        label, shape = plan["label"], plan["shape"]
        ops = self.patch_ops.get(plan["tensor"], [])
        if not ops:
            return  # nothing to recompute from: expected_edits says so
        if any(e.get("encoding") != RESULT_BITS for e in plan["edits"]):
            # Judged as it is without a patch: held to its recorded bits, not recomputed.
            N.cannot(f"{label}: an element target mixes delta and result-bits edits, so it is not recomputed from the "
                     "patch")
            plan["patch_unusable"] = True
            return
        src = self.ledger.get("source")
        source = {"model": src.get("model") if isinstance(src, dict) else None,
                  "index_sha256": self.base_index_sha, "representation": self.rep,
                  "payload_sha256": self.bc.reps[self.rep]["payload_sha256"]}
        origins = self.ledger.get("origins")
        origins = set(origins) if isinstance(origins, list) and all(isinstance(o, str) for o in origins) else set()
        footprint: dict[int, int] = {}
        unusable = False
        for j, op in enumerate(ops):
            where = f"{label} patch op {j}"
            parsed = self.plan_op(where, op, plan["tensor"], shape, source, from_patch=True)
            if parsed is None:
                unusable = True
                continue
            if op.get("digest") not in origins:
                L.violate(where, "the op's digest is not among the ledger's origins: the patch is not the one this "
                                 "container was compiled from")
                unusable = True
                continue
            for c in parsed.columns:
                if c in footprint:
                    L.violate(where, f"column {c} is also written by patch op {footprint[c]}: the ops of one tensor "
                                     "must have pairwise disjoint columns (§4)")
                    unusable = True
                    break
            for c in parsed.columns:
                footprint.setdefault(c, j)
            plan["ops"].append((j, op, parsed))
        if unusable:
            # The target is not refused: without usable ops it is still held to the bits the ledger records, exactly
            # as it is when no patch is given. A patch never makes the judgement weaker than the ledger's own.
            plan["ops"] = []
            plan["patch_unusable"] = True
            N.cannot(f"{label}: a patch op is refused (see the ledger half), so the tensor is not recomputed from it")

    def check_patch_removals_placed(self) -> None:
        """Every `remove_direction` op of the patch given must be one the ledger accounts for (§2, §3b):

        - on a tensor the ledger records by result bits, where it is held to the ledger's `origins` when that target
          is planned; or
        - on a tensor the ledger records as an operation target, where it must be one of the removals that target
          records, by an intact digest. The ledger's own record of the op is what is judged there.

        One anywhere else is not an op this container was compiled from as its ledger tells it. This reads the
        ledger's targets as written, so a target refused for another reason is not also reported as missing."""
        if not self.patch_ops:
            return
        targets = self.ledger.get("targets")
        result_bits: set[str] = set()
        recorded: dict[str, set[str]] = {}
        for t in targets if isinstance(targets, list) else []:
            if not isinstance(t, dict) or not isinstance(t.get("tensor"), str):
                continue
            edits, ops = t.get("edits"), t.get("operations")
            if isinstance(edits, list) and any(isinstance(e, dict) and e.get("encoding") == RESULT_BITS for e in edits):
                result_bits.add(t["tensor"])
            for op in ops if isinstance(ops, list) else []:
                if isinstance(op, dict) and op.get("op") == OP_REMOVE and isinstance(op.get("digest"), str):
                    recorded.setdefault(t["tensor"], set()).add(op["digest"])
        unplaced = self.patch_ops.get(UNPLACED)
        if unplaced:
            self.L.violate("patch", f"the patch holds {len(unplaced)} remove_direction op(s) that name no tensor")
        for tensor, ops in sorted((k, v) for k, v in self.patch_ops.items() if k is not UNPLACED):
            if tensor in result_bits:
                continue
            for j, op in enumerate(ops):
                try:
                    intact = op.get("digest") in recorded.get(tensor, ()) and op_digest(op) == op["digest"]
                except BAD_INPUT:
                    intact = False
                if not intact:
                    self.L.violate(f"patch removal {j} on {tensor}",
                                   "the ledger records no result-bits target for this tensor and no such op in an "
                                   "operation target: the patch is not the one this container was compiled from")

    def check_patch_elements(self, plans) -> None:
        """§3b: all element targets together list at most MAX_PATCH_ELEMENTS elements (inclusive)."""
        self.L.measure("element-target elements (§3b)", f"{self.patch_elements} of {MAX_PATCH_ELEMENTS}")
        if self.patch_elements > MAX_PATCH_ELEMENTS:
            self.L.violate("ledger", f"element targets list {self.patch_elements} elements, over MAX_PATCH_ELEMENTS "
                                     f"{MAX_PATCH_ELEMENTS} (§3b)")
            for plan in plans:
                if plan and plan["kind"] == "edits" and not plan["refused"]:
                    plan["refused"] = True
                    self.N.cannot(f"{plan['label']}: the element targets exceed MAX_PATCH_ELEMENTS")

    def check_work(self, plans) -> None:
        # Removals read from a supplied patch count too: §5 bounds one compile's structured ops together.
        work = sum(p.work() for plan in plans if plan for _, _, p in plan["ops"])
        self.L.measure("structured work (multiply-adds, §5)", f"{work} of {MAX_STRUCTURED_WORK}")
        if work > MAX_STRUCTURED_WORK:
            self.L.violate("ledger", f"the structured ops need {work} multiply-adds, over MAX_STRUCTURED_WORK "
                                     f"{MAX_STRUCTURED_WORK} (§5)")
            for plan in plans:
                if plan and plan["ops"] and not plan["refused"]:
                    plan["refused"] = True
                    self.N.cannot(f"{plan['label']}: the compile exceeds MAX_STRUCTURED_WORK, so nothing is recomputed")

    # -- §7 step 3 (and 6): recompute and compare every element -----------------------
    def compute_target(self, plan: dict) -> None:
        L, N = self.L, self.N
        label, name, (rows, cols) = plan["label"], plan["tensor"], plan["shape"]
        base, base_raw, _ = tensor_bits(self.bc, self.rep, name)
        new, new_raw, _ = tensor_bits(self.nc, self.rep, name)
        plan["base_raw"], plan["new_raw"] = base_raw, new_raw
        base2d, new2d = base.reshape(rows, cols), new.reshape(rows, cols)
        t = plan["target"]
        if plan["kind"] == "operations":
            base_sha, new_sha = hashlib.sha256(base_raw).hexdigest(), hashlib.sha256(new_raw).hexdigest()
            if t.get("base_tensor_sha256") != base_sha:
                L.violate(label, f"base_tensor_sha256 is not the base tensor's digest ({base_sha[:12]})")
            if t.get("result_tensor_sha256") != new_sha:
                L.violate(label, f"result_tensor_sha256 is not the compiled tensor's digest ({new_sha[:12]})")
        if plan["refused"] or self.stale:
            return
        expected = self.expected_operations(plan, base2d) if plan["kind"] == "operations" \
            else self.expected_edits(plan, base2d, new2d)
        if expected is None:
            return
        footprint = np.zeros(cols, dtype=bool)
        for _, _, p in plan["ops"]:
            footprint[p.columns] = True
        self.compare(label, base2d, new2d, expected, footprint)

    def expected_operations(self, plan: dict, base2d: np.ndarray):
        L, N = self.L, self.N
        t, label = plan["target"], plan["label"]
        expected = base2d.copy()
        role = self.tensor_role(plan["tensor"])
        computed_total, recorded_total, sham = 0, 0, True
        for j, op, parsed in plan["ops"]:
            where = f"{label} op {j}"
            try:
                result = parsed.apply(base2d, tensor_shape=plan["shape"], tensor_role=role)  # each op on the BASE (§4)
            except V.Refusal as e:
                L.violate(where, f"the op must be refused: {e.code} ({e.detail})")
                N.cannot(f"{where}: refused ({e.code}), so the tensor is not reconstructed")
                return None
            cols = np.asarray(parsed.columns, dtype=np.int64)
            expected[:, cols] = result[:, cols]
            changed = int(np.count_nonzero(result[:, cols] != base2d[:, cols]))
            computed_total += changed
            recorded = op.get("changed_elements")
            recorded_total += recorded if is_int(recorded) else 0
            zero = parsed.kind == OP_LOW_RANK and parsed.zero_valued()
            sham = sham and zero
            if zero and changed:
                raise AssertionError("a zero-valued op changed an element")  # the selection makes this impossible
            if recorded != changed:
                what = "a zero-valued op (§4a) never changes an element" if zero else "recomputed"
                L.violate(where, f"changed_elements {recorded} != {changed} ({what})")
            if not zero and changed == 0:
                L.violate(where, "the op changes no element and is not zero-valued: an edit not declared as an "
                                 "identity must change something, so it must be refused (§4a)")
        if t.get("changed_elements") != recorded_total:
            L.violate(label, f"changed_elements {t.get('changed_elements')} is not the sum of its ops' "
                             f"({recorded_total})")
        if t.get("changed_elements") != computed_total:
            L.violate(label, f"changed_elements {t.get('changed_elements')} != {computed_total} recomputed")
        if sham:
            self.shams += 1
            if t.get("result_tensor_sha256") != t.get("base_tensor_sha256"):
                L.violate(label, "a sham (every op zero-valued) must record result_tensor_sha256 = base_tensor_sha256")
        elif computed_total == 0 or t.get("result_tensor_sha256") == t.get("base_tensor_sha256"):
            L.violate(label, "the result must differ from the base unless the target is a sham (§6)")
        self.expected_changes += computed_total
        return expected

    def expected_from_patch(self, plan: dict, base2d: np.ndarray):
        """A result-bits element target recomputed from the supplied patch's `remove_direction` ops: each op on the
        base, its columns joined (§4), and the ledger's edits held to exactly the elements that change."""
        L, N = self.L, self.N
        label = plan["label"]
        expected = base2d.copy()
        role = self.tensor_role(plan["tensor"])
        for j, _, parsed in plan["ops"]:
            where = f"{label} patch op {j}"
            try:
                result = parsed.apply(base2d, tensor_shape=plan["shape"], tensor_role=role)
            except V.Refusal as e:
                L.violate(where, f"the op must be refused: {e.code} ({e.detail})")
                N.cannot(f"{where}: refused ({e.code}), so the tensor is not reconstructed")
                return None
            cols = np.asarray(parsed.columns, dtype=np.int64)
            if not np.any(result[:, cols] != base2d[:, cols]):
                L.violate(where, "the op changes no element: it must be refused, not compiled")
            expected[:, cols] = result[:, cols]
        recorded = {(e["row"], e["col"]): e for e in plan["edits"]}
        changed = {(int(r), int(c)) for r, c in zip(*np.nonzero(expected != base2d))}
        for r, c in sorted(changed - set(recorded))[:OFFENDING_LIMIT]:
            L.violate(f"{label} ({r}, {c})", "the patch's ops change this element and the ledger does not record it")
        for (r, c), e in recorded.items():
            where = f"{label} ({r}, {c})"
            if e["old_bits"] != int(base2d[r, c]):
                L.violate(where, f"old_bits {e['old_bits']:04x} is not the base's {int(base2d[r, c]):04x}")
            if (r, c) not in changed:
                L.violate(where, "the ledger records an edit the patch's ops do not make")
            elif e["new_bits"] != int(expected[r, c]):
                L.violate(where, f"new_bits {e['new_bits']:04x} is not the recomputed {int(expected[r, c]):04x}")
        self.expected_changes += len(changed)
        self.recomputed_from_patch += 1
        return expected

    def expected_edits(self, plan: dict, base2d: np.ndarray, new2d: np.ndarray):
        L, N = self.L, self.N
        label = plan["label"]
        if plan["ops"]:
            return self.expected_from_patch(plan, base2d)
        expected = base2d.copy()
        recomputable = True
        #: Why an edit could not be recomputed, for the numerical half's reason: result bits, or the rounding rule.
        unrecomputed = set()
        for e in plan["edits"]:
            r, c = e["row"], e["col"]
            where = f"{label} ({r}, {c})"
            if e["old_bits"] != int(base2d[r, c]):
                L.violate(where, f"old_bits {e['old_bits']:04x} is not the base's {int(base2d[r, c]):04x}")
            if e.get("encoding") == RESULT_BITS:
                # The ledger records the result of an op it does not record: nothing to recompute it from.
                recomputable = False
                unrecomputed.add(RESULT_BITS)
                expected[r, c] = e["new_bits"]
                continue
            if self.ledger.get("rounding") != DELTA_ROUNDING:
                L.cannot(f"{where}: delta rounding {self.ledger.get('rounding')!r} is not {DELTA_ROUNDING!r}")
                recomputable = False
                unrecomputed.add("rounding")
                # Not recomputed, but the container is still held to the bits the ledger says it wrote (below).
                expected[r, c] = e["new_bits"]
                continue
            if (e["delta_bits"] & V.F32_EXP_MASK) == V.F32_EXP_MASK:
                # Checked before anything reads the bits as a number: an infinity or a NaN has no value to compare.
                L.violate(where, f"delta_bits {e['delta_bits']:08x} is not finite: the delta must be refused")
                recomputable = False
                continue
            if not delta_reads_as(e["delta"], e["delta_bits"]):
                L.violate(where, f"delta {written(e['delta'])} does not read as the binary32 of delta_bits "
                                 f"{e['delta_bits']:08x}")
            if (int(base2d[r, c]) & V.BF16_EXP_MASK) == V.BF16_EXP_MASK:
                L.violate(where, "the base element is not finite: the delta must be refused")
                recomputable = False
                continue
            try:
                want = exact_sum_to_bf16(int(base2d[r, c]), e["delta_bits"])
            except numconv.Overflow:
                L.violate(where, "the sum overflows BF16: the delta must be refused")
                recomputable = False
                continue
            if e["new_bits"] != want:
                L.violate(where, f"new_bits {e['new_bits']:04x} is not the recomputed {want:04x}")
            expected[r, c] = want
            self.expected_changes += int(want != int(base2d[r, c]))
        if not recomputable:
            # Still hold the container to what the ledger says it wrote, under the ledger half.
            mism = int(np.count_nonzero(new2d != expected))
            if mism:
                L.violate(label, f"{mism} elements differ from the base with the ledger's recorded bits", mism)
            if RESULT_BITS in unrecomputed:
                why = "and the patch's ops on this tensor could not be used" if plan.get("patch_unusable") \
                    else "and the patch given holds no remove_direction op on this tensor" if self.patch_ops is not None \
                    else "so its numerics cannot be recomputed from the ledger alone; give the patch to recompute them"
                N.cannot(f"{label}: an element target records result bits of an op that is not in the ledger, {why}")
            if "rounding" in unrecomputed:
                N.cannot(f"{label}: its deltas are under rounding rule {written(self.ledger.get('rounding'))}, which "
                         f"this contract does not implement, so they are not recomputed")
            if not unrecomputed:
                N.cannot(f"{label}: an edit has no finite sum to recompute (the ledger half says which), so the "
                         "tensor is not reconstructed")
            return None
        return expected

    def compare(self, label: str, base2d, new2d, expected, footprint) -> None:
        self.N.judged = True
        rows, cols = base2d.shape
        self.elements_compared += rows * cols
        bad = new2d != expected
        count = int(np.count_nonzero(bad))
        if not count:
            return
        changed = expected != base2d
        inside = np.broadcast_to(footprint[None, :], bad.shape)
        written_bad = int(np.count_nonzero(bad & changed))
        untouched_bad = int(np.count_nonzero(bad & ~changed & inside))
        outside_bad = int(np.count_nonzero(bad & ~inside))
        i = int(np.flatnonzero(bad.reshape(-1))[0])
        r, c = divmod(i, cols)
        self.N.violate(label, f"{count} elements differ from the recomputed tensor ({written_bad} that the ops change, "
                              f"{untouched_bad} inside the footprint whose expected bits are the "
                              f"base's, {outside_bad} outside it); first at {position(i, cols)}: expected {int(expected[r, c]):04x}, found "
                              f"{int(new2d[r, c]):04x}", count)

    # -- §7 step 4: everything else ---------------------------------------------------
    def check_rest(self, plans) -> None:
        L = self.L
        names = {p["tensor"] for p in plans if p}
        bseg, nseg = self.bc.seg(self.rep), self.nc.seg(self.rep)
        if [(e.name, e.dtype, e.shape, e.offset, e.len) for e in bseg.tensors] != \
                [(e.name, e.dtype, e.shape, e.offset, e.len) for e in nseg.tensors] \
                or self.bc.header(self.rep) != self.nc.header(self.rep):
            L.violate(f"{self.rep} segment header", "the edited segment's header differs from the base's")
        seen = set()
        for p in plans:
            if p:
                if p["tensor"] in seen:
                    L.violate(p["label"], "the tensor is the subject of more than one target")
                seen.add(p["tensor"])
        others = 0
        for e in bseg.tensors:
            if e.name in names or e.name not in nseg.by_name:
                if e.name not in nseg.by_name:
                    L.violate(f"{self.rep}/{e.name}", "absent from the compiled container")
                continue
            others += 1
            braw, nraw = self.bc.read(self.rep, e.name), self.nc.read(self.rep, e.name)
            if braw != nraw:
                if e.dtype == BF16 and len(braw) == len(nraw):
                    b, n = np.frombuffer(braw, "<u2"), np.frombuffer(nraw, "<u2")
                    diff = np.flatnonzero(b != n)
                    cols = e.shape[-1] if e.shape else 1
                    L.violate(f"{self.rep}/{e.name}", f"a tensor the ledger does not edit differs from the base in "
                                                      f"{diff.size} elements, first at {position(int(diff[0]), cols)}",
                              int(diff.size))
                else:
                    L.violate(f"{self.rep}/{e.name}", "a tensor the ledger does not edit differs from the base")
        L.measure("tensors of the edited representation compared byte for byte", others)
        self.check_index()
        self.check_files()
        self.check_derived()

    def check_index(self) -> None:
        L = self.L
        base, new = self.base_index, self.new_index
        allowed = {(LEDGER_POINTER,)}
        allowed |= {("representations", self.rep, f) for f in CANONICAL_INDEX_FIELDS}
        allowed |= {("representations", r, f) for r in self.derived for f in DERIVED_INDEX_FIELDS}
        diffs = []

        def walk(a, b, path):
            if isinstance(a, dict) and isinstance(b, dict):
                for k in sorted(set(a) | set(b)):
                    p = path + (k,)
                    if p in allowed:
                        continue
                    if k not in a or k not in b:
                        diffs.append(p)
                    else:
                        walk(a[k], b[k], p)
            elif a != b or type(a) is not type(b):
                diffs.append(path)

        walk(base, new, ())
        for p in diffs:
            L.violate(f"index.json {'.'.join(map(str, p))}", "differs from the base; a compile may change only the "
                                                             "edited and re-derived representations' digests and the "
                                                             "ledger pointer")

    def check_files(self) -> None:
        L = self.L
        segs = {self.bc.reps[self.rep]["segment"]} | {self.bc.reps[r]["segment"] for r in self.derived}
        may_change = set(FILES_THAT_MAY_CHANGE) | {self.ledger_rel} | segs
        for rel in sorted(set(self.base_files) | set(self.new_files)):
            if rel in NOT_JUDGED_FILES:
                continue
            if rel == self.ledger_rel and rel not in self.base_files:
                continue
            if rel not in self.base_files or rel not in self.new_files:
                L.violate(rel, "present in only one of the containers")
            elif rel not in may_change and self.base_files[rel] != self.new_files[rel]:
                L.violate(rel, "a file outside the edited and re-derived segments differs from the base; §7 step 4 "
                               "permits only index.json and the ledger to change")
        L.measure("files compared", len(self.base_files))

    def check_derived(self) -> None:
        """§7 step 4: the re-derived representations name the compiled canonical payload. Digests only: they are not
        re-quantised."""
        L = self.L
        canon_now = self.nc.reps[self.rep]["payload_sha256"]  # the reader checked it against the segment's bytes
        now = sorted(r for r, e in self.nc.reps.items() if e.get("compiled_from") == self.rep)
        if now != self.derived:
            L.violate("derived representations", f"compiled container re-derives {now}, the base {self.derived}")
        identical, total = 0, 0
        for rid in self.derived:
            if rid not in self.nc.reps:
                continue
            e = self.nc.reps[rid]
            if e.get("source_representation_digest") != canon_now:
                L.violate(f"index.json {rid}", "source_representation_digest is not the compiled canonical payload")
            b, n = self.bc.seg(rid), self.nc.seg(rid)
            if [(t.name, t.dtype, t.shape) for t in b.tensors] != [(t.name, t.dtype, t.shape) for t in n.tensors]:
                L.violate(f"{rid} segment", "the re-derived representation's tensor table differs from the base's")
                continue
            for t in b.tensors:
                total += 1
                identical += self.bc.read(rid, t.name) == self.nc.read(rid, t.name)
        if total:
            L.measure("re-derived tensors byte-identical to the base (informational)", f"{identical}/{total}")

    def check_result_digests(self) -> None:
        L, res = self.L, self.ledger.get("result")
        if not isinstance(res, dict):
            L.violate("result", "the ledger has no result object")
            return
        canon, entry = canonical_object(res), self.nc.reps[self.rep]
        for field in CANONICAL_INDEX_FIELDS:
            if canon.get(field) != entry[field]:
                L.violate(f"result.canonical.{field}", f"is not the compiled {self.rep} {field}")
        derived = res.get("derived")
        if not isinstance(derived, list):
            L.violate("result.derived", "is not a list")
            return
        named = sorted(d.get("representation") for d in derived if isinstance(d, dict)
                       and isinstance(d.get("representation"), str))
        if named != self.derived or len(derived) != len(self.derived):
            L.violate("result.derived", f"names {named}, the compile re-derives {self.derived}")
        for d in derived:
            rid = d.get("representation") if isinstance(d, dict) else None
            if rid not in self.nc.reps:
                continue
            ne = self.nc.reps[rid]
            for field in ("encoding", "payload_sha256", "segment_sha256", "encoder", "source_representation_digest"):
                if d.get(field) != ne.get(field):
                    L.violate(f"result.derived[{rid}].{field}", "differs from the compiled index.json")
            if d.get("source_representation_digest") != entry["payload_sha256"]:
                L.violate(f"result.derived[{rid}]", "does not derive from the compiled canonical payload")
        self.engine["encoders"] = {d.get("representation"): d.get("encoder") for d in derived if isinstance(d, dict)}


def canonical_object(section: dict) -> dict:
    """A ledger section's `canonical` object. Anything that is not an object holds no field, so every field of it is
    reported as not the container's, as for an absent one."""
    canon = section.get("canonical")
    return canon if isinstance(canon, dict) else {}


def could_not(out: dict, *reasons: str) -> dict:
    out.update(status="could_not_evaluate", violations=0, offending=[], reasons=list(reasons))
    return out


def evaluate(out: dict, base: str, container: str, patch: bytes | None = None,
             patch_problem: str | None = None, judge_class: type[Judge] = Judge) -> dict:
    """Fill `out` with the two verdicts and the combined status. Never raises for a bad input. `patch`, when given, is
    the bytes of the `.vlp` the container was compiled from: it supplies the `remove_direction` ops a v4 ledger records
    only by their result bits (§3b), so those tensors can be recomputed too. Bytes, not a path: the caller reads the
    file once and reports the digest of what is judged here. `patch_problem`: why a patch that was asked for could
    not be read at all; the ledger is then judged without it and the numerical half says so. `judge_class`: the
    judge of the ledger schema asked about (this module's, unless `weight_patches_v2v3.py` passes its own)."""
    out["recomputed_from"] = judge_class.RECOMPUTED_FROM
    if patch is not None:
        out["recomputed_from"] += judge_class.RECOMPUTED_FROM_PATCH
    judge = judge_class(base, container)
    judge.patch = patch
    if patch_problem is not None:
        judge.patch_problem = f"the patch given cannot be used: {patch_problem}"
    judge.recomputed_from_patch = 0
    judge.shams = 0
    judge.expected_changes = 0
    judge.elements_compared = 0
    try:
        judge.run()
    except CannotEvaluate as e:
        judge.L.cannot(str(e))
        judge.N.cannot(str(e))
    except RecursionError:
        for half in (judge.L, judge.N):
            half.cannot("an input can't be read: it is nested more deeply than this reader follows")
    except RuntimeError as e:
        judge.L.cannot(f"the platform cannot run the profiles: {e}")
        judge.N.cannot(f"the platform cannot run the profiles: {e}")
    except BAD_INPUT as e:
        reason = f"an input can't be read: {type(e).__name__}: {e}"
        judge.L.cannot(reason)
        judge.N.cannot(reason)
    moved = settle(getattr(judge, "base_files", None), getattr(judge, "new_files", None))
    if moved:  # nothing judged from bytes that changed under it stands
        for half in (judge.L, judge.N):
            half.offending.clear()
            half.cannot(moved)
        judge.stale, judge.digests_checked = None, 0
    N, L = judge.N, judge.L
    N.measure("elements compared", judge.elements_compared)
    N.measure("elements expected to change", judge.expected_changes)
    N.measure("sham targets (every op zero-valued)", judge.shams)
    if patch is not None:
        N.measure("result-bits targets recomputed from the patch given", judge.recomputed_from_patch)
    halves = {NUMERICAL: N.report(), LEDGER: L.report()}
    stale = getattr(judge, "stale", None)
    digest_findings = any("digest is not intact" in o["detail"] for o in L.offending)
    digest_state = "violated" if digest_findings else "satisfied" if judge.digests_checked else "could_not_evaluate"
    binding = "could_not_evaluate" if stale is None else "violated" if stale else "satisfied"
    statuses = [h["status"] for h in halves.values()]
    status = "satisfied" if all(s == "satisfied" for s in statuses) else \
        "violated" if "violated" in statuses else "could_not_evaluate"
    offending = sorted(N.offending + L.offending, key=lambda o: -o["violations"])
    if len(offending) > OFFENDING_LIMIT:  # the protocol: `offending` sums to `violations`, so fold the tail into one
        tail = offending[OFFENDING_LIMIT - 1:]
        offending = offending[:OFFENDING_LIMIT - 1] + [{
            "name": f"{len(tail)} further findings", "violations": sum(o["violations"] for o in tail),
            "detail": "listed in full under `verdicts`", "half": ",".join(sorted({o["half"] for o in tail}))}]
    out.update(
        status=status,
        violations=N.violations() + L.violations() if status == "violated" else 0,
        offending=offending if status == "violated" else [],
        reasons=[f"{NUMERICAL}: {r}" for r in N.reasons] + [f"{LEDGER}: {r}" for r in L.reasons],
        verdicts=halves,
        failed_halves=[k for k, h in halves.items() if h["status"] != "satisfied"],
        numerical_satisfaction=halves[NUMERICAL]["status"],
        ledger_integrity=halves[LEDGER]["status"],
        provenance=halves[LEDGER]["status"],
        provenance_detail={"base_binding": binding, "op_digest": digest_state, "operand_origin": NOT_CHECKED},
        engine_reported=judge.engine,
        measurements=N.measurements + L.measurements + [{"name": "not established",
                                                         "value": "; ".join(judge.not_established)}],
    )
    if status == "could_not_evaluate" and not out["reasons"]:
        out["reasons"] = ["nothing was judged"]
    files = (getattr(judge, "base_files", None), getattr(judge, "new_files", None))
    for side, held in (("base", files[0]), ("container", files[1])):
        if held is not None:
            out[side]["sha256"] = digest_or_none(held)
            out["measurements"] += report_resolution(out[side], FILES_READ[side], held)
    return out


def digest_or_none(files: dict[str, tuple[int, str]]) -> str | None:
    """The container digest, or None for a container that has none: a file name that is not valid UTF-8 has no place
    in it. An answer with no digest to hold its input to is withdrawn by the caller, never left standing."""
    try:
        return container_digest(files)
    except ValueError:
        return None
