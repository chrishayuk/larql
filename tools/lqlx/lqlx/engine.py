"""The executor: statements in, artifacts out.

Three kinds of artifact, each content-addressed and each naming the one
before it by hash:

- a **feature**: how a direction was derived (capture, plane, populations,
  estimator, procedure) and the bytes of `u`;
- an **intervention**: the transform requested (op, tensor, operands by
  hash, resolved columns, numerics profile) against one exact base tensor;
- a **model**: the weight bytes produced, with the interventions that
  produced them.

Observational statements add evidence (writer rankings, measurements,
verifications). They never change a model. A statement that cannot do
exactly what it says raises `LqlxError` and writes nothing.
"""

import hashlib
import json
import math
import os
import shutil

from . import contract as contracts
from . import features, lang, metrics
from . import numerics as n

OBJECTS = "objects"
MODELS = "models"
CAPTURES = "captures"
REFS = "refs.json"
MODEL_JSON = "model.json"
PROVENANCE_JSON = "provenance.json"
DIALECT_FILE = "dialect"
CONTRACT_JSON = "experiment.json"
LEDGER_JSON = "spend.json"
COST_COMPILE = "compile"
COST_PREVIEW = "preview"
STAGING_SUFFIX = ".staging"
PRECISIONS = ("F64",)
ENCODING_RESULT_BITS = "RESULT_BITS"
ENCODING_F32_DELTA = "F32_DELTA"
PREVIEW = 5
SHORT = 12
#: How many strongest writers `COMPARE ... METRICS PROJECTION` checks for overlap.
TOP_WRITERS_COMPARED = 8
MODE_EXACT = "EXACT"
MODE_PROVENANCE = "PROVENANCE"


class LqlxError(Exception):
    """A statement that was refused. Nothing was written."""


class VerifyFailed(LqlxError):
    """`VERIFY ... EXACT` found the model differs from the requested transform."""


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sha256_of(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def _read_json(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _write_json(path, value):
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(value, handle, sort_keys=True, indent=1)
        handle.write("\n")
    os.replace(temporary, path)


def _name_ok(name):
    return bool(name) and all(ch.isalnum() or ch in "-_." for ch in name) and name not in (".", "..")


def tensor_name(tensor, layer):
    return f"layers.{layer}.{tensor}"


class Store:
    """The on-disk root: models, captures, immutable objects and named refs."""

    def __init__(self, root):
        self.root = root
        for sub in (OBJECTS, MODELS, CAPTURES):
            os.makedirs(os.path.join(root, sub), exist_ok=True)

    # objects
    def put(self, artifact):
        digest = sha256_of(artifact)
        path = os.path.join(self.root, OBJECTS, digest + ".json")
        if not os.path.exists(path):
            _write_json(path, artifact)
        return digest

    def get(self, digest):
        path = os.path.join(self.root, OBJECTS, digest + ".json")
        if not os.path.exists(path):
            raise LqlxError(f"artifact {digest[:SHORT]} is not in the store")
        artifact = _read_json(path)
        if sha256_of(artifact) != digest:
            raise LqlxError(f"artifact {digest[:SHORT]} does not match its own hash")
        return artifact

    def objects(self):
        directory = os.path.join(self.root, OBJECTS)
        for entry in sorted(os.listdir(directory)):
            if entry.endswith(".json"):
                yield entry[: -len(".json")], _read_json(os.path.join(directory, entry))

    # refs
    def refs(self):
        path = os.path.join(self.root, REFS)
        return _read_json(path) if os.path.exists(path) else {"features": {}, "patches": {}}

    def bind(self, kind, name, digest):
        refs = self.refs()
        if name in refs[kind]:
            raise LqlxError(f"{kind[:-1]} {name!r} already exists; names are never rebound")
        refs[kind][name] = digest
        _write_json(os.path.join(self.root, REFS), refs)

    def resolve(self, kind, name):
        digest = self.refs()[kind].get(name)
        if digest is None:
            raise LqlxError(f"no {kind[:-1]} named {name!r}")
        return digest

    # models and captures
    def model_dir(self, name):
        return os.path.join(self.root, MODELS, name)

    def load_model(self, name):
        if not _name_ok(name):
            raise LqlxError(f"{name!r} is not a valid model name")
        path = os.path.join(self.model_dir(name), MODEL_JSON)
        if not os.path.exists(path):
            raise LqlxError(f"no model or vindex named {name!r}")
        model = _read_json(path)
        for tensor, body in model["tensors"].items():
            bits = [n.hex_to_bf16(x) for x in body["bf16"]]
            rows, cols = body["shape"]
            if len(bits) != rows * cols or n.tensor_sha256(bits) != body["sha256"]:
                raise LqlxError(f"tensor {tensor} of {name!r} does not match its recorded hash")
            body["bits"] = bits
        return model

    def load_provenance(self, name):
        path = os.path.join(self.model_dir(name), PROVENANCE_JSON)
        return _read_json(path) if os.path.exists(path) else None

    def load_capture(self, name):
        if not _name_ok(name):
            raise LqlxError(f"{name!r} is not a valid capture name")
        path = os.path.join(self.root, CAPTURES, name + ".json")
        if not os.path.exists(path):
            raise LqlxError(f"no capture named {name!r}")
        raw = _read_json(path)
        rows = [
            {
                **{k: v for k, v in row.items() if k != "planes"},
                "planes": {
                    plane: [n.hex_to_f64(x) for x in values] for plane, values in row["planes"].items()
                },
            }
            for row in raw["rows"]
        ]
        return {"raw": raw, "rows": rows, "sha256": sha256_of(raw)}


def _write_fixture(root, model, captures):
    store = Store(root)
    directory = store.model_dir(model["name"])
    if os.path.exists(directory):
        raise LqlxError(f"{directory} already exists")
    os.makedirs(directory)
    _write_json(os.path.join(directory, MODEL_JSON), model)
    for capture in captures:
        _write_json(os.path.join(root, CAPTURES, capture["name"] + ".json"), capture)


def init_fixture(root):
    """Write the synthetic model and its capture into a fresh root."""
    from . import fixture

    model, capture, facts = fixture.build()
    _write_fixture(root, model, [capture])
    return facts


def read_dialect(root):
    """The language version a root is pinned to; the latest if it names none."""
    path = os.path.join(root, DIALECT_FILE)
    if not os.path.exists(path):
        return lang.LATEST
    with open(path, encoding="utf-8") as handle:
        dialect = handle.read().strip()
    if dialect not in lang.DIALECTS:
        raise LqlxError(f"this root names an unknown dialect {dialect!r}")
    return dialect


def read_contract(root):
    path = os.path.join(root, CONTRACT_JSON)
    return _read_json(path) if os.path.exists(path) else None


def compiled_vindexes(store):
    """The names of the compiled vindexes in a root: every model with a provenance record."""
    directory = os.path.join(store.root, MODELS)
    return sorted(
        name
        for name in os.listdir(directory)
        if not name.endswith(STAGING_SUFFIX) and store.load_provenance(name) is not None
    )


def read_ledger(root):
    path = os.path.join(root, LEDGER_JSON)
    return _read_json(path) if os.path.exists(path) else []


def spent(store, contract):
    """Budget units spent in a root. A contract that only caps compiles counts vindexes."""
    if "budget_units" in contract["resources"]:
        return sum(entry["cost"] for entry in read_ledger(store.root))
    return len(compiled_vindexes(store))


def init_overlap(root, seed, dialect=lang.LATEST, noisy=False):
    """Write an overlap model, its open captures and its experiment contract."""
    from . import fixture3

    if dialect not in lang.DIALECTS:
        raise LqlxError(f"unknown dialect {dialect!r}")
    if noisy:
        return _init_contract_root(
            root, fixture3.build(seed, fixture3.NOISY_MODEL_NAME), contracts.OVERLAP_NOISY, dialect
        )
    built = fixture3.build(seed)
    _write_fixture(root, built["model"], [built["captures"][name] for name in fixture3.OPEN_CAPTURES])
    with open(os.path.join(root, DIALECT_FILE), "w", encoding="utf-8") as handle:
        handle.write(dialect + "\n")
    _write_json(os.path.join(root, CONTRACT_JSON), contracts.OVERLAP)
    return {"model": built["model"]["name"], "captures": list(fixture3.OPEN_CAPTURES)}


def _init_contract_root(root, built, contract, dialect):
    from . import fixture3

    _write_fixture(root, built["model"], [built["captures"][name] for name in fixture3.OPEN_CAPTURES])
    with open(os.path.join(root, DIALECT_FILE), "w", encoding="utf-8") as handle:
        handle.write(dialect + "\n")
    _write_json(os.path.join(root, CONTRACT_JSON), contract)
    return {"model": built["model"]["name"], "captures": list(fixture3.OPEN_CAPTURES)}


def init_two_signal(root, seed, dialect=lang.LATEST):
    """Write the two-signal model and its open captures. The sealed capture
    and the ground truth are never written to a lab root."""
    from . import fixture2

    if dialect not in lang.DIALECTS:
        raise LqlxError(f"unknown dialect {dialect!r}")
    built = fixture2.build(seed)
    _write_fixture(root, built["model"], [built["captures"][name] for name in fixture2.OPEN_CAPTURES])
    with open(os.path.join(root, DIALECT_FILE), "w", encoding="utf-8") as handle:
        handle.write(dialect + "\n")
    return {"model": built["model"]["name"], "captures": list(fixture2.OPEN_CAPTURES)}


class Session:
    def __init__(self, root):
        self.store = Store(root)
        self.dialect = read_dialect(root)
        self.contract = read_contract(root)
        self.model = None
        self.patch = None  # {"name", "interventions": [digest], "compiled": {...} | None}

    # ── entry points ────────────────────────────────────────────────────

    def run(self, text):
        """Execute a program. Returns the output lines of every statement."""
        out = []
        for statement in lang.parse(text, self.dialect):
            out.extend(self.execute(statement))
        if self.patch is not None:
            raise LqlxError(f"patch {self.patch['name']!r} was never closed with END PATCH")
        return out

    def execute(self, statement):
        return getattr(self, "_" + statement["op"])(statement)

    # ── helpers ─────────────────────────────────────────────────────────

    def _need_model(self):
        if self.model is None:
            raise LqlxError("no model in use; start with USE MODEL '<name>'")
        return self.model

    def _tensor(self, model, tensor, layer):
        name = tensor_name(tensor, layer)
        if name not in model["tensors"]:
            known = ", ".join(sorted(model["tensors"]))
            raise LqlxError(f"{model['name']!r} has no tensor {name}; it has: {known}")
        return name, model["tensors"][name]

    def _feature(self, ref):
        """Load a named direction. `ref` is a name, or `{"noun", "name"}` from the parser.

        Features (derived from data) and constructed directions share one
        namespace. When the statement says which it expects, a mismatch is
        refused: a constructed direction has no populations and no evidence.
        """
        name = ref["name"] if isinstance(ref, dict) else ref
        digest = self.store.resolve("features", name)
        artifact = self.store.get(digest)
        if isinstance(ref, dict) and ref["noun"].lower() != artifact["type"]:
            raise LqlxError(
                f"{name!r} is a {artifact['type']}, not a {ref['noun'].lower()}; "
                f"write {artifact['type'].upper()} '{name}'"
            )
        u = [n.hex_to_f64(x) for x in artifact["u"]]
        if n.f64_vector_sha256(u) != artifact["u_sha256"]:
            raise LqlxError(f"{artifact['type']} {name!r}: the stored direction does not match its hash")
        return digest, artifact, u

    def _rederive(self, artifact):
        """Recompute a direction's bytes from what its artifact says produced them."""
        if artifact["type"] == "direction":
            made = artifact["construction"]
            other = None
            if made["orthogonal_to"] is not None:
                other = self._rederive(self.store.get(made["orthogonal_to"]))
            return features.random_direction(made["seed"], made["dim"], other)
        capture = self.store.load_capture(artifact["capture"]["name"])
        if capture["sha256"] != artifact["capture"]["sha256"]:
            raise VerifyFailed(f"feature {artifact['name']!r}: its capture has changed on disk")
        u, _ = features.derive(
            capture["rows"],
            artifact["plane"],
            tuple(artifact["positive"]),
            tuple(artifact["negative"]),
            control=artifact["control"],
            shuffle_seed=artifact["shuffle_seed"],
        )
        return u

    def _summary(self, artifact):
        """One line saying where a direction came from."""
        if artifact["type"] == "direction":
            made = artifact["construction"]
            line = f"random, {made['generator']} seed {made['seed']} dim {made['dim']}"
            if made["orthogonal_to"] is not None:
                line += f", orthogonal to {self.store.get(made['orthogonal_to'])['name']}"
            return line
        line = (
            f"{artifact['estimator']} / {artifact['procedure']} on {artifact['capture']['name']} "
            f"plane {artifact['plane']}"
        )
        if artifact["control"]:
            line += f", controlled for {artifact['control']}"
        if artifact["shuffle_seed"] is not None:
            line += f", LABELS SHUFFLED seed {artifact['shuffle_seed']}"
        return line

    def _projections(self, body, u, route=n.NATIVE):
        rows, cols = body["shape"]
        if len(u) != rows:
            raise LqlxError(
                f"the feature has {len(u)} components but the tensor has {rows} rows"
            )
        return [n.column_projection(body["bits"], rows, cols, u, j, route) for j in range(cols)]

    def _rank(self, body, u, by, capture_name, tensor):
        """Score every column. Returns `(order, projections, scores, rule)`."""
        projections = self._projections(body, u)
        if by == "PROJECTION":
            scores = [abs(c) for c in projections]
            rule = {"by": "PROJECTION", "score": "|u^T W[:, j]|"}
        else:
            capture = self.store.load_capture(capture_name)
            plane = capture["raw"].get("inputs", {}).get(tensor)
            if plane is None:
                raise LqlxError(f"capture {capture_name!r} records no input plane for {tensor}")
            ordered = features.canonical_rows(capture["rows"])
            scores = []
            for j, c in enumerate(projections):
                total = 0.0
                for row in ordered:
                    total = total + c * row["planes"][plane][j]
                scores.append(abs(total / float(len(ordered))))
            rule = {
                "by": "CONTRIBUTION",
                "score": "|mean over capture rows of (u^T W[:, j]) * input[j]|",
                "capture": capture_name,
                "capture_sha256": capture["sha256"],
                "input_plane": plane,
            }
        order = sorted(range(len(scores)), key=lambda j: (-scores[j], j))
        return order, projections, scores, rule

    # ── observational statements ────────────────────────────────────────

    def _use(self, s):
        if self.patch is not None:
            raise LqlxError("USE MODEL is not allowed inside an open patch")
        self.model = self.store.load_model(s["model"])
        shapes = ", ".join(
            f"{name} {body['shape']} sha256 {body['sha256'][:SHORT]}"
            for name, body in sorted(self.model["tensors"].items())
        )
        return [f"Using model {s['model']}: {shapes}"]

    def _define_feature(self, s):
        model = self._need_model()
        if s["precision"] not in PRECISIONS:
            raise LqlxError(f"unsupported PRECISION {s['precision']}; supported: {', '.join(PRECISIONS)}")
        if s["estimator"] not in features.ESTIMATORS:
            raise LqlxError(
                f"unsupported ESTIMATOR {s['estimator']}; supported: {', '.join(features.ESTIMATORS)}"
            )
        if not _name_ok(s["name"]):
            raise LqlxError(f"{s['name']!r} is not a valid feature name")
        capture = self.store.load_capture(s["capture"])
        plane = s["plane"] or capture["raw"].get("default_plane")
        if plane is None or plane not in capture["raw"]["planes"]:
            known = ", ".join(sorted(capture["raw"]["planes"]))
            raise LqlxError(f"capture {s['capture']!r} has no plane {plane!r}; it has: {known}")
        try:
            u, evidence = features.derive(
                capture["rows"],
                plane,
                tuple(s["positive"]),
                tuple(s["negative"]),
                control=s["control"],
                shuffle_seed=s["shuffle_seed"],
            )
        except features.FeatureError as error:
            raise LqlxError(f"DEFINE FEATURE {s['name']!r}: {error}") from None
        artifact = {
            "type": "feature",
            "name": s["name"],
            "captured_from_model": capture["raw"]["model"],
            "defined_in_model": model["name"],
            "capture": {"name": s["capture"], "sha256": capture["sha256"]},
            "plane": plane,
            "plane_was_default": s["plane"] is None,
            "positive": s["positive"],
            "negative": s["negative"],
            "estimator": s["estimator"],
            "control": s["control"],
            "shuffle_seed": s["shuffle_seed"],
            "procedure": features.PROCEDURE,
            "u": [n.f64_to_hex(x) for x in u],
            "u_sha256": n.f64_vector_sha256(u),
            "evidence": {
                "n_positive": evidence["n_positive"],
                "n_negative": evidence["n_negative"],
                "raw_norm": n.f64_to_hex(evidence["raw_norm"]),
                "dprime_in_sample": n.f64_to_hex(evidence["dprime_in_sample"]),
                "control_groups_used": evidence["control_groups_used"],
                "control_groups_skipped": evidence["control_groups_skipped"],
            },
        }
        digest = self.store.put(artifact)
        self.store.bind("features", s["name"], digest)
        note = " (capture default)" if s["plane"] is None else ""
        control = f", controlled for {s['control']}" if s["control"] else ""
        shuffle = f", LABELS SHUFFLED seed {s['shuffle_seed']}" if s["shuffle_seed"] is not None else ""
        return [
            f"Feature {s['name']}: {s['estimator']} on plane {plane}{note}{control}{shuffle}",
            f"  populations: {evidence['n_positive']} positive, {evidence['n_negative']} negative",
            f"  in-sample d' {evidence['dprime_in_sample']:.3f} (separation, not evidence of effect)",
            f"  direction sha256 {artifact['u_sha256'][:SHORT]}  artifact {digest[:SHORT]}",
        ]

    def _define_direction(self, s):
        self._need_model()
        if not _name_ok(s["name"]):
            raise LqlxError(f"{s['name']!r} is not a valid direction name")
        other_digest, other = None, None
        if s["orthogonal_to"] is not None:
            other_digest, _, other = self._feature(s["orthogonal_to"])
        try:
            u = features.random_direction(s["seed"], s["dim"], other)
        except features.FeatureError as error:
            raise LqlxError(f"DEFINE DIRECTION {s['name']!r}: {error}") from None
        artifact = {
            "type": "direction",
            "name": s["name"],
            "construction": {
                "method": "random",
                "generator": features.RANDOM_GENERATOR,
                "seed": s["seed"],
                "dim": s["dim"],
                "orthogonal_to": other_digest,
            },
            "procedure": features.PROCEDURE,
            "u": [n.f64_to_hex(x) for x in u],
            "u_sha256": n.f64_vector_sha256(u),
        }
        digest = self.store.put(artifact)
        self.store.bind("features", s["name"], digest)
        out = [f"Direction {s['name']}: {self._summary(artifact)}"]
        if other is not None:
            out.append(f"  cosine with {s['orthogonal_to']['name']}: {features.dot(u, other):+.3e}")
        out.append("  a constructed control: it has no populations and no evidence behind it")
        out.append(f"  direction sha256 {artifact['u_sha256'][:SHORT]}  artifact {digest[:SHORT]}")
        return out

    def _compare(self, s):
        left_digest, left, a = self._feature(s["left"])
        right_digest, right, b = self._feature(s["right"])
        if len(a) != len(b):
            raise LqlxError(
                f"{left['name']!r} has {len(a)} components and {right['name']!r} has {len(b)}"
            )
        record = {"type": "comparison", "left": left_digest, "right": right_digest, "metrics": {}}
        out = [f"{left['type'].capitalize()} {left['name']} against {right['type']} {right['name']}:"]
        if "COSINE" in s["metrics"]:
            cosine = features.dot(a, b)
            record["metrics"]["cosine"] = n.f64_to_hex(cosine)
            out.append(f"  cosine {cosine:+.6f}   shared energy (cosine squared) {cosine * cosine:.6f}")
        if "PROJECTION" in s["metrics"]:
            if s["tensor"] is None:
                raise LqlxError("the PROJECTION metric needs IN <tensor> AT LAYER <n>")
            name, body = self._tensor(self._need_model(), s["tensor"], s["layer"])
            pa, pb = self._projections(body, a), self._projections(body, b)
            profile = features.dot(pa, pb) / math.sqrt(features.dot(pa, pa) * features.dot(pb, pb))
            top = min(TOP_WRITERS_COMPARED, len(pa))

            def strongest(values):
                return set(sorted(range(len(values)), key=lambda j: (-abs(values[j]), j))[:top])

            shared = sorted(strongest(pa) & strongest(pb))
            record["metrics"]["projection"] = {
                "tensor": name,
                "tensor_sha256": body["sha256"],
                "profile_cosine": n.f64_to_hex(profile),
                "top": top,
                "shared_top_writers": shared,
            }
            out.append(
                f"  in {name}: cosine of the two column-projection profiles {profile:+.6f}; "
                f"{len(shared)} of the top {top} writers are shared {shared}"
            )
        out.append("  (geometry only: says nothing about separation or about effect)")
        out.append(f"  evidence {self.store.put(record)[:SHORT]}")
        return out

    def _describe_capture(self, s):
        capture = self.store.load_capture(s["capture"])
        raw, rows = capture["raw"], features.canonical_rows(capture["rows"])
        out = [
            f"Capture {s['capture']} (sha256 {capture['sha256'][:SHORT]}), recorded from model {raw['model']}",
            f"  rows: {len(rows)}, ids {rows[0]['id']}..{rows[-1]['id']}, "
            f"positions {min(r['position'] for r in rows)}..{max(r['position'] for r in rows)}",
        ]
        for plane, width in sorted(raw["planes"].items()):
            role = "default plane" if plane == raw.get("default_plane") else ""
            for tensor, input_plane in sorted(raw.get("inputs", {}).items()):
                if input_plane == plane:
                    role = f"input of {tensor}"
            out.append(f"  plane {plane}: {width} values per row" + (f" ({role})" if role else ""))
        for field in features.PREDICATE_FIELDS:
            if field not in rows[0]:
                continue
            counts = {}
            for row in rows:
                counts[row[field]] = counts.get(row[field], 0) + 1
            listed = ", ".join(f"'{value}' ({count})" for value, count in sorted(counts.items()))
            out.append(f"  field {field}: {listed}")
        labels = sorted({row["label"] for row in rows})
        for prompt in sorted({row["prompt"] for row in rows}):
            cells = ", ".join(
                f"{label} {sum(1 for r in rows if r['prompt'] == prompt and r['label'] == label)}"
                for label in labels
            )
            out.append(f"    prompt '{prompt}': {cells}")
        for tensor, plane in sorted(raw.get("inputs", {}).items()):
            width = raw["planes"][plane]
            silent = [j for j in range(width) if all(row["planes"][plane][j] == 0.0 for row in rows)]
            out.append(
                f"  input columns of {tensor} that are zero on every row: {silent if silent else 'none'}"
            )
        return out

    def _measure_change(self, s):
        before, after = self.store.load_model(s["before"]), self.store.load_model(s["after"])
        name, old = self._tensor(before, s["tensor"], s["layer"])
        _, new = self._tensor(after, s["tensor"], s["layer"])
        if old["shape"] != new["shape"]:
            raise LqlxError(f"{name} has different shapes in {s['before']!r} and {s['after']!r}")
        needs_direction = [m for m in s["metrics"] if m in ("TARGET", "ORTHOGONAL_NORM")]
        if needs_direction and s["along"] is None:
            raise LqlxError(f"{', '.join(needs_direction)} need ALONG FEATURE|DIRECTION '<name>'")
        along_digest, u = None, None
        if s["along"] is not None:
            along_digest, _, u = self._feature(s["along"])
        capture = self.store.load_capture(s["capture"])
        plane = capture["raw"].get("inputs", {}).get(name)
        if plane is None:
            raise LqlxError(f"capture {s['capture']!r} records no input plane for {name}")
        if s["group_by"] is not None and s["group_by"] not in features.PREDICATE_FIELDS:
            raise LqlxError(
                f"unsupported GROUP BY field {s['group_by']!r}; "
                f"supported: {', '.join(features.PREDICATE_FIELDS)}"
            )
        if s["group_by"] is not None and any(s["group_by"] not in r for r in capture["rows"]):
            raise LqlxError(f"capture {s['capture']!r} has no field {s['group_by']!r}")
        rows_n, cols = old["shape"]
        if u is not None and len(u) != rows_n:
            raise LqlxError(f"the direction has {len(u)} components but the tensor has {rows_n} rows")
        delta = [n.bf16_to_f64(b) - n.bf16_to_f64(a) for a, b in zip(old["bits"], new["bits"])]
        base = [n.bf16_to_f64(a) for a in old["bits"]]
        touched = sorted({i % cols for i, d in enumerate(delta) if d != 0.0})
        changed = sum(1 for a, b in zip(old["bits"], new["bits"]) if a != b)

        def through(weights, x):
            out = []
            for r in range(rows_n):
                total = 0.0
                for j in range(cols):
                    total = total + weights[r * cols + j] * x[j]
                out.append(total)
            return out

        groups = {}
        for row in features.canonical_rows(capture["rows"]):
            key = "all rows" if s["group_by"] is None else f"{s['group_by']} '{row[s['group_by']]}'"
            x = row["planes"][plane]
            change = through(delta, x)
            total = math.sqrt(features.dot(change, change))
            output = through(base, x)
            entry = groups.setdefault(key, {"n": 0, "target": 0.0, "orth": 0.0, "total": 0.0, "base": 0.0,
                                            "target_sq": 0.0, "total_sq": 0.0})
            entry["n"] += 1
            entry["total"] += total
            entry["total_sq"] += total * total
            entry["base"] += math.sqrt(features.dot(output, output))
            if u is not None:
                along = features.dot(change, u)
                rest = [change[k] - along * u[k] for k in range(rows_n)]
                entry["target"] += along
                entry["target_sq"] += along * along
                entry["orth"] += math.sqrt(features.dot(rest, rest))

        record = {
            "type": "change",
            "tensor": name,
            "before": {"model": s["before"], "tensor_sha256": old["sha256"]},
            "after": {"model": s["after"], "tensor_sha256": new["sha256"]},
            "capture": {"name": s["capture"], "sha256": capture["sha256"]},
            "along": along_digest,
            "elements_changed": changed,
            "columns_touched": touched,
            "groups": {},
        }
        out = [
            f"Change of {name} from {s['before']} to {s['after']} on {s['capture']}:",
            f"  weights: {changed} elements changed in {len(touched)} column(s) {touched}",
        ]
        for key in sorted(groups):
            g = groups[key]
            count = float(g["n"])
            parts = []
            stored = {"rows": g["n"], "mean_base_output_norm": n.f64_to_hex(g["base"] / count)}
            if "TARGET" in s["metrics"]:
                parts.append(f"target {g['target'] / count:+.6f}")
                stored["target"] = n.f64_to_hex(g["target"] / count)
            if "ORTHOGONAL_NORM" in s["metrics"]:
                parts.append(f"orthogonal norm {g['orth'] / count:.6f}")
                stored["orthogonal_norm"] = n.f64_to_hex(g["orth"] / count)
            if "TOTAL_NORM" in s["metrics"]:
                parts.append(f"total norm {g['total'] / count:.6f}")
                stored["total_norm"] = n.f64_to_hex(g["total"] / count)
            if u is not None and g["total_sq"] > 0:
                share = g["target_sq"] / g["total_sq"]
                parts.append(f"share of squared change along the direction {share:.4f}")
                stored["share_along"] = n.f64_to_hex(share)
            parts.append(f"unedited output norm {g['base'] / count:.6f}")
            record["groups"][key] = stored
            out.append(f"  {key} ({g['n']}): " + "   ".join(parts))
        out.append(
            "  (means over capture rows of the change in the layer's output, for the same inputs; "
            "not a behavioural evaluation)"
        )
        out.append(f"  evidence {self.store.put(record)[:SHORT]}")
        return out

    def _show_experiment(self, s):
        if self.contract is None:
            raise LqlxError("this root carries no experiment contract")
        operations = [COST_COMPILE] + ([COST_PREVIEW] if self.dialect in lang.PLANNING else [])
        return contracts.describe(self.contract, spent(self.store, self.contract), operations)

    # ── the experiment contract ─────────────────────────────────────────

    def _charge(self, operation, what):
        """Charge one operation to the root's budget, or refuse it. Call before any write."""
        if self.contract is None:
            return
        units, costs = contracts.budget(self.contract)
        cost = costs.get(operation, 0)
        used = spent(self.store, self.contract)
        if used + cost > units:
            raise LqlxError(
                f"{operation.upper()} refused: it costs {cost} and this root has {units - used} of "
                f"{units} budget unit(s) left; see SHOW EXPERIMENT"
            )
        if "budget_units" in self.contract["resources"]:
            ledger = read_ledger(self.store.root)
            ledger.append({"operation": operation, "cost": cost, "what": what})
            _write_json(os.path.join(self.store.root, LEDGER_JSON), ledger)

    def _experiment_report(self, edited_bits, edited_name, along, capture_name):
        """Measure the contract's metrics for `edited_bits` against the contract's base."""
        if self.contract is None:
            raise LqlxError("this root carries no experiment contract")
        if "tensor" not in self.contract:
            raise LqlxError("this root's contract does not declare its metrics; it cannot be measured")
        tensor = self.contract["tensor"]
        base = self.store.load_model(self.contract["base_model"])["tensors"][tensor]
        along_digest, _, u = self._feature(along)
        if len(u) != base["shape"][0]:
            raise LqlxError(
                f"the direction has {len(u)} components but {tensor} has {base['shape'][0]} rows"
            )
        capture_name = capture_name or self.contract["validate_on"]
        capture = self.store.load_capture(capture_name)
        plane = capture["raw"].get("inputs", {}).get(tensor)
        if plane is None:
            raise LqlxError(f"capture {capture_name!r} records no input plane for {tensor}")
        rows = features.canonical_rows(capture["rows"])
        try:
            values = metrics.evaluate(
                self.contract,
                base["shape"],
                [n.bf16_to_f64(b) for b in base["bits"]],
                [n.bf16_to_f64(b) for b in edited_bits],
                rows,
                [row["planes"][plane] for row in rows],
                u,
            )
        except metrics.MetricError as error:
            raise LqlxError(str(error)) from None
        edited_sha = n.tensor_sha256(edited_bits)
        objective = self.contract["objective"]["maximize"]
        lines = []
        for name, value in values.items():
            error = value["standard_error"]
            line = f"  {name} {value['value']:+.6f}"
            line += f"   jackknife standard error {error:.6f}" if error is not None else ""
            if name == objective:
                line += "   (objective: maximize)"
            else:
                line += f"   bound >= {value['minimum']}: " + ("met" if value["met"] else "NOT MET")
                if error is not None and error > 0:
                    line += f", by {(value['value'] - value['minimum']) / error:+.1f} standard errors"
            lines.append(line)
        lines += [
            f"  measured on capture {capture_name}, along {self.store.get(along_digest)['name']}; "
            f"the sealed capture and the true direction may differ",
            f"  {tensor} sha256 {edited_sha[:SHORT]}",
            "  (a fixed-input tensor replay against the contract; not a behavioural evaluation)",
        ]
        record = {
            "tensor": tensor,
            "tensor_sha256": edited_sha,
            "base_tensor_sha256": base["sha256"],
            "of": edited_name,
            "contract": sha256_of(self.contract),
            "capture": {"name": capture_name, "sha256": capture["sha256"]},
            "along": along_digest,
            "metrics": {
                name: {
                    "value": n.f64_to_hex(v["value"]),
                    "standard_error": None if v["standard_error"] is None else n.f64_to_hex(v["standard_error"]),
                    "met": v["met"],
                }
                for name, v in values.items()
            },
        }
        return lines, record

    def _measure_experiment(self, s):
        model = self.store.load_model(s["target"])
        if self.contract is None or "tensor" not in self.contract:
            raise LqlxError("this root carries no measurable experiment contract")
        bits = model["tensors"][self.contract["tensor"]]["bits"]
        lines, record = self._experiment_report(bits, s["target"], s["along"], s["capture"])
        record["type"] = "experiment_measurement"
        evidence = self.store.put(record)
        return [
            f"Experiment {self.contract['experiment']} measured on {s['target']}:",
            *lines,
            f"  evidence {evidence[:SHORT]}",
        ]

    def _preview(self, s):
        if self.patch is None or not self.patch["interventions"]:
            raise LqlxError("PREVIEW needs an open patch with at least one intervention")
        if self.patch["compiled"] is not None:
            raise LqlxError("this patch is already compiled; measure the vindex instead")
        if self.contract is None or "tensor" not in self.contract:
            raise LqlxError("this root carries no measurable experiment contract")
        tensor = self.contract["tensor"]
        projected = self._apply(self.model, self.patch["interventions"], n.NATIVE)
        bits = projected.get(tensor, self.model["tensors"][tensor]["bits"])
        lines, record = self._experiment_report(
            bits, f"open patch {self.patch['name']}", s["along"], s["capture"]
        )
        self._charge(COST_PREVIEW, f"patch {self.patch['name']} on {self.model['name']}")
        record.update(
            {
                "type": "preview",
                "base_model": self.model["name"],
                "interventions": list(self.patch["interventions"]),
                "tensors": {t: n.tensor_sha256(b) for t, b in projected.items()},
            }
        )
        evidence = self.store.put(record)
        base = self.model["tensors"][tensor]["bits"]
        changed = sum(1 for a, b in zip(base, bits) if a != b)
        return [
            f"Preview of open patch {self.patch['name']} on {self.model['name']} "
            f"({len(self.patch['interventions'])} intervention(s), {changed} elements would change):",
            *lines,
            "  nothing was compiled; COMPILE CURRENT must produce exactly these bytes",
            f"  preview {evidence[:SHORT]}",
        ]

    def _rollback_patch(self, s):
        if self.patch is None:
            raise LqlxError("ROLLBACK PATCH without BEGIN PATCH")
        if self.patch["compiled"] is not None:
            raise LqlxError("this patch is compiled; close it with END PATCH")
        name, self.patch = self.patch["name"], None
        return [f"Patch {name} rolled back: nothing was sealed and the name is free"]

    def _show_store(self, s):
        refs = self.store.refs()
        out = ["Models and compiled vindexes:"]
        for name in sorted(os.listdir(os.path.join(self.store.root, MODELS))):
            if name.endswith(STAGING_SUFFIX):
                continue
            provenance = self.store.load_provenance(name)
            origin = "base model" if provenance is None else (
                f"patch {provenance['patch']} on {provenance['base_model']}"
            )
            out.append(f"  {name}: {origin}")
        out.append("Features and directions:")
        for name, digest in sorted(refs["features"].items()):
            artifact = self.store.get(digest)
            out.append(f"  {artifact['type']} {name}: {self._summary(artifact)}")
        out.append("Patches:")
        for name, digest in sorted(refs["patches"].items()):
            patch = self.store.get(digest)
            compiled = patch["compiled"]["vindex"] if patch["compiled"] else "not compiled"
            out.append(f"  {name}: on {patch['base_model']}, compiled as {compiled}")
        out.append("Captures:")
        for entry in sorted(os.listdir(os.path.join(self.store.root, CAPTURES))):
            out.append(f"  {entry[: -len('.json')]}")
        return out

    def _describe(self, s):
        digest, artifact, u = self._feature(s["feature"])
        if artifact["type"] == "direction":
            return [
                f"Direction {artifact['name']} (artifact {digest[:SHORT]})",
                f"  {self._summary(artifact)}",
                "  a constructed control: it has no populations and no evidence behind it",
            ]
        capture = self.store.load_capture(artifact["capture"]["name"])
        stale = capture["sha256"] != artifact["capture"]["sha256"]
        energy = sorted((x * x for x in u), reverse=True)
        top = sum(energy[: max(1, len(u) // 4)])
        out = [
            f"Feature {artifact['name']} (artifact {digest[:SHORT]})",
            f"  {self._summary(artifact)}",
            f"  capture {artifact['capture']['name']} sha256 {artifact['capture']['sha256'][:SHORT]}"
            + ("  ** the capture on disk has changed since **" if stale else ""),
            f"  positive {artifact['positive'][0]} = {artifact['positive'][1]!r}, "
            f"negative {artifact['negative'][0]} = {artifact['negative'][1]!r}",
            f"  energy in the largest {max(1, len(u) // 4)} of {len(u)} components: {top:.3f}",
        ]
        if artifact["shuffle_seed"] is not None:
            out.append(
                "  the direction comes from shuffled labels; MEASURE still reports the true "
                "populations named above"
            )
        if not stale and artifact["shuffle_seed"] is None:
            prompts = sorted({row["prompt"] for row in capture["rows"]})
            cosines = []
            for held_out in prompts:
                rows = [row for row in capture["rows"] if row["prompt"] != held_out]
                try:
                    other, _ = features.derive(
                        rows,
                        artifact["plane"],
                        tuple(artifact["positive"]),
                        tuple(artifact["negative"]),
                        control=artifact["control"],
                    )
                except features.FeatureError:
                    continue
                cosines.append(math.fsum(a * b for a, b in zip(u, other)))
            if cosines:
                out.append(
                    f"  leave-one-prompt-out cosine: min {min(cosines):.4f} over {len(cosines)} prompts"
                )
        return out

    def _find_writers(self, s):
        model = self._need_model()
        name, body = self._tensor(model, s["tensor"], s["layer"])
        digest, named, u = self._feature(s["feature"])
        order, projections, scores, rule = self._rank(body, u, s["by"], s["capture"], name)
        cols = body["shape"][1]
        if not 1 <= s["top"] <= cols:
            raise LqlxError(f"TOP {s['top']} is outside 1..{cols}")
        # The running share is of the ranking's own score, so it means the same
        # thing under either rule: squared projection, or absolute contribution.
        weights = [c * c for c in projections] if s["by"] == "PROJECTION" else scores
        share_of = "write energy" if s["by"] == "PROJECTION" else "contribution"
        total_weight = math.fsum(weights)
        chosen = order[: s["top"]]
        artifact = {
            "type": "writers",
            "feature": digest,
            "model": model["name"],
            "tensor": name,
            "tensor_sha256": body["sha256"],
            "rule": rule,
            "top": s["top"],
            "columns_in_rank_order": chosen,
            "projections": {str(j): n.f64_to_hex(projections[j]) for j in chosen},
        }
        grouped = None
        if s.get("group_by") is not None:
            capture = self.store.load_capture(s["capture"])
            plane = rule["input_plane"]
            grouped = {}
            for value in self._group_values(capture, s["group_by"]):
                rows = [
                    row for row in features.canonical_rows(capture["rows"])
                    if str(row[s["group_by"]]) == value
                ]
                means = {}
                for j in chosen:
                    total = 0.0
                    for row in rows:
                        total = total + projections[j] * row["planes"][plane][j]
                    means[j] = total / float(len(rows))
                grouped[value] = means
            artifact["group_by"] = s["group_by"]
            artifact["group_means"] = {
                value: {str(j): n.f64_to_hex(x) for j, x in means.items()}
                for value, means in grouped.items()
            }
        evidence = self.store.put(artifact)
        out = [f"Writers of {named['name']} in {name}, by {rule['by']} (score {rule['score']}):"]
        running = 0.0
        for rank, j in enumerate(chosen, 1):
            running += weights[j]
            share = running / total_weight if total_weight > 0 else 0.0
            out.append(
                f"  {rank:>2}. column {j:>3}  projection {projections[j]:+.6f}  "
                f"score {scores[j]:.6f}  cumulative {share_of} {share:.3f}"
            )
        if grouped is not None:
            values = sorted(grouped)
            out.append(
                f"  signed mean of (u^T W[:, j]) * input[j] over the rows of each {s['group_by']} "
                f"group, and the spread (largest minus smallest):"
            )
            for j in chosen:
                cells = "   ".join(f"'{value}' {grouped[value][j]:+.6f}" for value in values)
                spread = max(grouped[v][j] for v in values) - min(grouped[v][j] for v in values)
                out.append(f"      column {j:>3}  {cells}   spread {spread:.6f}")
            out.append("  (the ranking above is over all rows; the groups do not change it)")
        out.append("  (projections onto the direction; not a causal claim)")
        out.append(f"  evidence {evidence[:SHORT]}")
        return out

    def _population_means(self, body, u, capture, artifact, tensor, group=None):
        """Mean of `u^T W input` over the positive and the negative rows.

        `group=(field, value)` keeps only the rows with that value. A
        population with no rows comes back as `(None, 0)`.
        """
        plane = capture["raw"].get("inputs", {}).get(tensor)
        if plane is None:
            raise LqlxError(f"capture {capture['raw']['name']!r} records no input plane for {tensor}")
        projections = self._projections(body, u)
        ordered = features.canonical_rows(capture["rows"])

        def mean_for(predicate):
            values = []
            for row in ordered:
                if group is not None and str(row[group[0]]) != group[1]:
                    continue
                if features.matches(row, tuple(predicate)):
                    total = 0.0
                    for j, c in enumerate(projections):
                        total = total + c * row["planes"][plane][j]
                    values.append(total)
            if not values:
                return None, 0
            running = 0.0
            for value in values:
                running = running + value
            return running / float(len(values)), len(values)

        return mean_for(artifact["positive"]), mean_for(artifact["negative"]), plane

    def _group_values(self, capture, field):
        if field not in features.PREDICATE_FIELDS and field != "position":
            raise LqlxError(
                f"unsupported GROUP BY field {field!r}; "
                f"supported: {', '.join(features.PREDICATE_FIELDS)}, position"
            )
        if any(field not in row for row in capture["rows"]):
            raise LqlxError(f"capture {capture['raw']['name']!r} has no field {field!r}")
        return sorted({str(row[field]) for row in capture["rows"]})

    def _gaps(self, body, u, capture, populations, tensor, group_by):
        """The pooled gap and, with `group_by`, each group's gap and their plain mean.

        The stratified gap is the unweighted mean of the per-group gaps over
        the groups that hold both populations: every such group counts once,
        whatever its size.
        """
        (pos, n_pos), (neg, n_neg), plane = self._population_means(body, u, capture, populations, tensor)
        if pos is None or neg is None:
            raise LqlxError("a population is empty on this capture")
        out = {"pooled": {"positive": pos, "negative": neg, "n_positive": n_pos, "n_negative": n_neg,
                          "gap": pos - neg},
               "plane": plane, "groups": {}, "skipped": [], "stratified": None}
        if group_by is None:
            return out
        for value in self._group_values(capture, group_by):
            (gp, np_), (gn, nn), _ = self._population_means(
                body, u, capture, populations, tensor, (group_by, value)
            )
            if gp is None or gn is None:
                out["skipped"].append(value)
                continue
            out["groups"][value] = {"positive": gp, "negative": gn, "n_positive": np_,
                                    "n_negative": nn, "gap": gp - gn}
        if not out["groups"]:
            raise LqlxError(f"no {group_by} group holds both populations on this capture")
        total = 0.0
        for value in sorted(out["groups"]):
            total = total + out["groups"][value]["gap"]
        out["stratified"] = total / float(len(out["groups"]))
        return out

    def _measure(self, s):
        model = self._need_model() if s["vindex"] is None else self.store.load_model(s["vindex"])
        name, body = self._tensor(model, s["tensor"], s["layer"])
        digest, artifact, u = self._feature(s["feature"])
        populations, populations_digest = artifact, digest
        if s["populations"] is not None:
            populations_digest, populations, _ = self._feature({"noun": "FEATURE", "name": s["populations"]})
        elif artifact["type"] == "direction":
            raise LqlxError(
                f"{artifact['name']!r} is a constructed direction and has no populations; "
                f"add FOR POPULATIONS OF FEATURE '<name>'"
            )
        capture = self.store.load_capture(s["capture"])
        group_by, relative_to = s.get("group_by"), s.get("relative_to")
        gaps = self._gaps(body, u, capture, populations, name, group_by)
        reference = None
        if relative_to is not None:
            ref_model = self.store.load_model(relative_to)
            _, ref_body = self._tensor(ref_model, s["tensor"], s["layer"])
            reference = self._gaps(ref_body, u, capture, populations, name, group_by)
        pooled = gaps["pooled"]

        def hexed(entry):
            return {k: (n.f64_to_hex(v) if isinstance(v, float) else v) for k, v in entry.items()}

        def reduction(after, before, what):
            if before == 0.0:
                raise LqlxError(f"the reference {what} is zero; a relative reduction is undefined")
            return 1.0 - after / before

        record = {
            "type": "measurement",
            "metric": "mean of u^T W input, per population",
            "feature": digest,
            "populations_of": populations_digest,
            "model": model["name"],
            "tensor": name,
            "tensor_sha256": body["sha256"],
            "capture": {"name": s["capture"], "sha256": capture["sha256"]},
            "input_plane": gaps["plane"],
            "positive_mean": n.f64_to_hex(pooled["positive"]),
            "negative_mean": n.f64_to_hex(pooled["negative"]),
            "n_positive": pooled["n_positive"],
            "n_negative": pooled["n_negative"],
        }
        out = [
            f"Write of {artifact['name']} by {name} in {model['name']} on {s['capture']}"
            + (f", populations of {populations['name']}" if populations is not artifact else "")
            + ":",
            f"  positive ({pooled['n_positive']} rows) {pooled['positive']:+.6f}   "
            f"negative ({pooled['n_negative']} rows) {pooled['negative']:+.6f}   "
            f"gap {pooled['gap']:+.6f}",
        ]
        if reference is not None:
            value = reduction(pooled["gap"], reference["pooled"]["gap"], "gap")
            out[-1] += f"   reduction {value:+.4f}"
            record["relative_to"] = {"model": relative_to, "tensor_sha256": ref_body["sha256"],
                                     "definition": "1 - gap / gap in the reference, same rows",
                                     "pooled_reduction": n.f64_to_hex(value)}
        if group_by is not None:
            record["group_by"] = group_by
            record["groups"] = {value: hexed(entry) for value, entry in gaps["groups"].items()}
            record["groups_skipped"] = gaps["skipped"]
            record["stratified_gap"] = n.f64_to_hex(gaps["stratified"])
            record["stratified_gap_definition"] = (
                "unweighted mean of the per-group gaps over groups holding both populations"
            )
            for value in sorted(gaps["groups"]):
                g = gaps["groups"][value]
                line = (
                    f"  {group_by} '{value}': positive ({g['n_positive']}) {g['positive']:+.6f}   "
                    f"negative ({g['n_negative']}) {g['negative']:+.6f}   gap {g['gap']:+.6f}"
                )
                if reference is not None and value in reference["groups"]:
                    line += f"   reduction {reduction(g['gap'], reference['groups'][value]['gap'], 'gap'):+.4f}"
                out.append(line)
            if gaps["skipped"]:
                out.append(
                    f"  skipped, one population empty: {group_by} "
                    + ", ".join(repr(v) for v in gaps["skipped"])
                )
            line = (
                f"  gap within {group_by}, averaged over {len(gaps['groups'])} group(s) "
                f"(each group counts once): {gaps['stratified']:+.6f}"
            )
            if reference is not None:
                value = reduction(gaps["stratified"], reference["stratified"], "stratified gap")
                line += f"   reduction {value:+.4f}"
                record["relative_to"]["stratified_reduction"] = n.f64_to_hex(value)
            out.append(line)
        if reference is not None:
            out.append(f"  (reduction is 1 - gap / the same gap in {relative_to})")
        out.append("  (the same capture inputs replayed through the tensor; not a behavioural evaluation)")
        out.append(f"  evidence {self.store.put(record)[:SHORT]}")
        return out

    def _history(self, s):
        model = self.store.load_model(s["vindex"])
        if self.store.load_provenance(s["vindex"]) is None:
            return [f"{s['vindex']} is a base model; it has no recorded history"]
        chain, name = [], s["vindex"]
        while True:
            provenance = self.store.load_provenance(name)
            if provenance is None:
                break
            chain.append((name, provenance))
            name = provenance["base_model"]
        out = [f"History of {s['vindex']}, from base model {name}:"]
        for step, (vindex, provenance) in enumerate(reversed(chain), 1):
            out.append(f"  step {step}: {provenance['base_model']} -> {vindex} (patch {provenance['patch']})")
            for digest in provenance["interventions"]:
                item = self.store.get(digest)
                source = self.store.get(item["feature"])
                out.extend(
                    [
                        f"    {source['type']} {source['name']} (artifact {item['feature'][:SHORT]}): "
                        f"{self._summary(source)}",
                        f"      direction sha256 {source['u_sha256'][:SHORT]}",
                        f"    intervention {item['op']} (artifact {digest[:SHORT]})",
                        f"      {item['tensor']}  base sha256 {item['base_tensor_sha256'][:SHORT]}",
                        f"      columns {item['columns']}  alpha {n.hex_to_f64(item['alpha'])!r}  "
                        f"numerics {item['numerics']}",
                    ]
                )
            out.append(
                f"    result: encoding {provenance['encoding']}, "
                f"{provenance['changed_elements']} elements changed"
            )
            for tensor, sha in sorted(provenance["tensors"].items()):
                out.append(f"      {tensor} sha256 {sha[:SHORT]}")
            # Verification is attached to the build: this vindex name, this sealed
            # patch and these output bytes. Matching bytes alone do not count.
            sealed = self.store.refs()["patches"].get(provenance["patch"])
            checks = [
                (digest, item)
                for digest, item in self.store.objects()
                if item.get("type") == "verification"
                and item["vindex"] == vindex
                and item["patch"] == sealed
                and item["vindex_tensors"] == provenance["tensors"]
            ]
            if not checks:
                out.append("    verification of this step: NONE RECORDED")
            for digest, item in checks:
                out.append(
                    f"    verification of this step: {item['mode']} {item['result']} "
                    f"(evidence {digest[:SHORT]})"
                )
        shas = {body["sha256"] for body in model["tensors"].values()}
        out.append("  evidence recorded against these exact weight bytes (under any vindex name):")
        for digest, item in self.store.objects():
            if item.get("type") == "verification" and set(item["vindex_tensors"].values()) == shas:
                out.append(
                    f"    verification {digest[:SHORT]}: {item['mode']} {item['result']}, "
                    f"of {item['vindex']} against patch {self.store.get(item['patch'])['name']}"
                )
            if item.get("type") == "measurement" and item["tensor_sha256"] in shas:
                positive, negative = n.hex_to_f64(item["positive_mean"]), n.hex_to_f64(item["negative_mean"])
                out.append(
                    f"    measurement {digest[:SHORT]}: write of {self.store.get(item['feature'])['name']} "
                    f"in {item['model']}: positive {positive:+.6f}, negative {negative:+.6f}"
                )
            if item.get("type") == "change" and item["after"]["tensor_sha256"] in shas:
                out.append(
                    f"    change {digest[:SHORT]}: from {item['before']['model']}, "
                    f"{item['elements_changed']} elements in columns {item['columns_touched']}"
                )
        return out

    # ── transformational statements ─────────────────────────────────────

    def _begin_patch(self, s):
        self._need_model()
        if self.patch is not None:
            raise LqlxError(f"patch {self.patch['name']!r} is already open")
        if not _name_ok(s["name"]):
            raise LqlxError(f"{s['name']!r} is not a valid patch name")
        if s["name"] in self.store.refs()["patches"]:
            raise LqlxError(f"patch {s['name']!r} already exists; names are never rebound")
        self.patch = {"name": s["name"], "interventions": [], "compiled": None}
        return [f"Patch {s['name']} opened on {self.model['name']}"]

    def _remove_direction(self, s):
        if self.patch is None:
            raise LqlxError("REMOVE DIRECTION is only allowed between BEGIN PATCH and END PATCH")
        if self.patch["compiled"] is not None:
            raise LqlxError("the patch is already compiled; open a new patch to change it")
        model = self.model
        name, body = self._tensor(model, s["tensor"], s["layer"])
        earlier = [
            self.store.get(digest)
            for digest in self.patch["interventions"]
            if self.store.get(digest)["tensor"] == name
        ]
        if earlier and self.dialect not in lang.MULTI_OP:
            raise LqlxError(f"the patch already edits {name}; one op per tensor")
        if s["numerics"] not in n.PROFILES:
            raise LqlxError(
                f"unknown NUMERICS {s['numerics']!r}; supported: {', '.join(n.PROFILES)}"
            )
        alpha = float(s["scale"])
        if math.isinf(alpha) or math.isnan(alpha):
            raise LqlxError("SCALE must be finite")
        allowed = contracts.scale_range(self.contract) if self.contract else None
        if allowed is not None and not allowed[0] <= alpha <= allowed[1]:
            raise LqlxError(
                f"SCALE {alpha} is outside this root's experiment contract "
                f"[{allowed[0]}, {allowed[1]}]; see SHOW EXPERIMENT"
            )
        feature_digest, feature, u = self._feature(s["feature"])
        cols = body["shape"][1]
        if s["columns"] is not None:
            columns = s["columns"]
            if any(b <= a for a, b in zip(columns, columns[1:])) or columns[-1] >= cols:
                raise LqlxError(f"COLUMNS must be strictly increasing and below {cols}")
            selection = {"rule": "explicit"}
        else:
            if not 1 <= s["top"] <= cols:
                raise LqlxError(f"TOP {s['top']} is outside 1..{cols}")
            order, _, _, rule = self._rank(body, u, s["by"], s["capture"], name)
            columns = sorted(order[: s["top"]])
            selection = {"rule": "top_writers", "top": s["top"], **rule}
        taken = sorted({j for item in earlier for j in item["columns"]} & set(columns))
        if taken:
            raise LqlxError(
                f"column(s) {taken} of {name} are already edited by this patch; the ops of a patch "
                f"must touch disjoint columns"
            )
        try:  # every refusal the op can raise is raised here, before anything is recorded
            n.remove_direction(body["bits"], *body["shape"], u, alpha, columns, s["numerics"])
        except n.Refusal as refusal:
            raise LqlxError(f"REMOVE DIRECTION refused: {refusal}") from None
        artifact = {
            "type": "intervention",
            "op": "remove_direction",
            "formula": "W[:, S] <- W[:, S] - alpha * u * (u^T W[:, S])",
            "base_model": model["name"],
            "tensor": name,
            "base_tensor_sha256": body["sha256"],
            "feature": feature_digest,
            "u_sha256": feature["u_sha256"],
            "alpha": n.f64_to_hex(alpha),
            "columns": columns,
            "selection": selection,
            "numerics": s["numerics"],
        }
        digest = self.store.put(artifact)
        self.patch["interventions"].append(digest)
        return [
            f"Intervention {digest[:SHORT]}: remove {feature['type']} {s['feature']} from {name}",
            f"  columns {columns} ({selection['rule']}), alpha {alpha!r}, numerics {s['numerics']}",
            f"  bound to direction {feature['u_sha256'][:SHORT]} and base tensor {body['sha256'][:SHORT]}",
        ]

    def _apply(self, model, interventions, route):
        """Recompute every tensor the interventions edit. Returns `{tensor: bits}`."""
        tensors = {}
        for digest in interventions:
            item = self.store.get(digest)
            body = model["tensors"][item["tensor"]]
            if body["sha256"] != item["base_tensor_sha256"]:
                raise LqlxError(
                    f"intervention {digest[:SHORT]} is bound to base tensor "
                    f"{item['base_tensor_sha256'][:SHORT]}, but {model['name']} has {body['sha256'][:SHORT]}"
                )
            feature = self.store.get(item["feature"])
            u = [n.hex_to_f64(x) for x in feature["u"]]
            if n.f64_vector_sha256(u) != item["u_sha256"]:
                raise LqlxError(f"intervention {digest[:SHORT]}: the direction is not the one it names")
            try:
                # Ops on one tensor touch disjoint columns, and each reads only its own
                # columns, so applying them in turn equals applying each to the base.
                tensors[item["tensor"]] = n.remove_direction(
                    tensors.get(item["tensor"], body["bits"]),
                    *body["shape"],
                    u,
                    n.hex_to_f64(item["alpha"]),
                    item["columns"],
                    item["numerics"],
                    route=route,
                )
            except n.Refusal as refusal:
                raise LqlxError(f"intervention {digest[:SHORT]} refused: {refusal}") from None
        return tensors

    def _compile(self, s):
        if self.patch is None or not self.patch["interventions"]:
            raise LqlxError("COMPILE needs an open patch with at least one intervention")
        if self.patch["compiled"] is not None:
            raise LqlxError("this patch is already compiled")
        if not _name_ok(s["output"]):
            raise LqlxError(f"{s['output']!r} is not a valid vindex name")
        final = self.store.model_dir(s["output"])
        if os.path.exists(final):
            raise LqlxError(f"{s['output']!r} already exists; COMPILE never overwrites")
        model = self.model
        new_tensors = self._apply(model, self.patch["interventions"], n.NATIVE)
        previews = []
        for digest, item in self.store.objects():
            if (
                item.get("type") == "preview"
                and item["base_model"] == model["name"]
                and item["interventions"] == self.patch["interventions"]
            ):
                if item["tensors"] != {t: n.tensor_sha256(b) for t, b in new_tensors.items()}:
                    raise LqlxError(
                        f"COMPILE refused: the result differs from preview {digest[:SHORT]} of the "
                        f"same interventions on the same base. Nothing was written."
                    )
                previews.append(digest)

        changed = 0
        inexpressible = []
        for tensor, bits in new_tensors.items():
            base = model["tensors"][tensor]["bits"]
            cols = model["tensors"][tensor]["shape"][1]
            for index, (old, new) in enumerate(zip(base, bits)):
                if old == new:
                    continue
                changed += 1
                if s["encoding"] == ENCODING_F32_DELTA and n.f32_delta_for(old, new) is None:
                    inexpressible.append((tensor, index // cols, index % cols))
        if inexpressible:
            preview = ", ".join(f"{t} ({r}, {c})" for t, r, c in inexpressible[:PREVIEW])
            raise LqlxError(
                f"COMPILE refused: {len(inexpressible)} element(s) cannot be expressed as one f32 "
                f"delta: {preview}. Nothing was written. Use ENCODING RESULT_BITS."
            )

        out_model = {
            "name": s["output"],
            "hidden_size": model["hidden_size"],
            "intermediate_size": model["intermediate_size"],
            "num_layers": model["num_layers"],
            "tensors": {},
        }
        for tensor, body in model["tensors"].items():
            bits = new_tensors.get(tensor, body["bits"])
            out_model["tensors"][tensor] = {
                "shape": body["shape"],
                "bf16": [n.bf16_to_hex(b) for b in bits],
                "sha256": n.tensor_sha256(bits),
            }
        provenance = {
            "base_model": model["name"],
            "base_tensors": {t: b["sha256"] for t, b in model["tensors"].items()},
            "patch": self.patch["name"],
            "interventions": list(self.patch["interventions"]),
            "encoding": s["encoding"],
            "changed_elements": changed,
            "tensors": {t: b["sha256"] for t, b in out_model["tensors"].items()},
        }
        if previews:
            provenance["previews"] = previews
        self._charge(COST_COMPILE, s["output"])
        staging = final + STAGING_SUFFIX
        shutil.rmtree(staging, ignore_errors=True)
        os.makedirs(staging)
        _write_json(os.path.join(staging, MODEL_JSON), out_model)
        _write_json(os.path.join(staging, PROVENANCE_JSON), provenance)
        os.rename(staging, final)
        self.patch["compiled"] = {"vindex": s["output"], "tensors": provenance["tensors"]}
        lines = [
            f"Compiled {s['output']} from {model['name']}: {changed} elements changed, "
            f"encoding {s['encoding']}"
        ]
        for tensor in sorted(new_tensors):
            lines.append(f"  {tensor} sha256 {out_model['tensors'][tensor]['sha256'][:SHORT]}")
        for digest in previews:
            lines.append(f"  the bytes are exactly those of preview {digest[:SHORT]}")
        return lines

    def _end_patch(self, s):
        if self.patch is None:
            raise LqlxError("END PATCH without BEGIN PATCH")
        artifact = {
            "type": "patch",
            "name": self.patch["name"],
            "base_model": self.model["name"],
            "interventions": self.patch["interventions"],
            "compiled": self.patch["compiled"],
        }
        digest = self.store.put(artifact)
        self.store.bind("patches", self.patch["name"], digest)
        name, self.patch = self.patch["name"], None
        return [f"Patch {name} sealed as {digest[:SHORT]} ({len(artifact['interventions'])} intervention(s))"]

    def _verify(self, s):
        patch_digest = self.store.resolve("patches", s["patch"])
        patch = self.store.get(patch_digest)
        base = self.store.load_model(patch["base_model"])
        vindex = self.store.load_model(s["vindex"])
        checks = []

        # 1. every direction is reproducible from what its artifact says produced it
        for digest in patch["interventions"]:
            item = self.store.get(digest)
            source = self.store.get(item["feature"])
            u = self._rederive(source)
            if n.f64_vector_sha256(u) != item["u_sha256"]:
                raise VerifyFailed(
                    f"{source['type']} {source['name']!r} re-derives to a different direction than the "
                    f"intervention is bound to"
                )
            origin = "its capture" if source["type"] == "feature" else "its construction"
            checks.append(f"{source['type']} {source['name']} re-derived from {origin}: same bytes")
            # 2. a recorded selection rule resolves to the recorded columns
            if item["selection"]["rule"] == "top_writers":
                body = base["tensors"][item["tensor"]]
                order, _, _, _ = self._rank(
                    body, u, item["selection"]["by"], item["selection"].get("capture"), item["tensor"]
                )
                if sorted(order[: item["selection"]["top"]]) != item["columns"]:
                    raise VerifyFailed(f"intervention {digest[:SHORT]}: the selection rule gives other columns")
                checks.append(f"selection rule re-resolved: columns {item['columns']}")

        # 3. the requested mathematics, recomputed by the independent route
        expected = self._apply(base, patch["interventions"], n.RATIONAL)
        mismatches, compared = [], 0
        for tensor, body in base["tensors"].items():
            want = expected.get(tensor, body["bits"])
            have = vindex["tensors"].get(tensor)
            if have is None or have["shape"] != body["shape"]:
                raise VerifyFailed(f"{s['vindex']!r} has no tensor {tensor} of the base's shape")
            cols = body["shape"][1]
            for index, (w, h) in enumerate(zip(want, have["bits"])):
                compared += 1
                if w != h:
                    mismatches.append((tensor, index // cols, index % cols, w, h))
        provenance_problems = []
        if s["mode"] == MODE_PROVENANCE:
            provenance = self.store.load_provenance(s["vindex"])
            if provenance is None:
                provenance_problems.append("the vindex carries no provenance record")
            else:
                if provenance["patch"] != patch["name"]:
                    provenance_problems.append(f"it was compiled by patch {provenance['patch']!r}")
                if provenance["interventions"] != patch["interventions"]:
                    provenance_problems.append("its recorded interventions are not this patch's")
                if provenance["base_model"] != patch["base_model"]:
                    provenance_problems.append(f"its recorded base is {provenance['base_model']!r}")
                if provenance["base_tensors"] != {t: b["sha256"] for t, b in base["tensors"].items()}:
                    provenance_problems.append("its recorded base tensors are not the base model's")
                if provenance["tensors"] != {t: b["sha256"] for t, b in vindex["tensors"].items()}:
                    provenance_problems.append("its recorded output hashes are not its bytes")
            if patch["compiled"] is None or patch["compiled"]["vindex"] != s["vindex"]:
                target = patch["compiled"]["vindex"] if patch["compiled"] else "nothing"
                provenance_problems.append(f"the sealed patch names {target!r} as its compiled output")
        # One word for the outcome of the mode that was asked for. A failed check is
        # recorded too: the record of a failure is evidence, and history must not
        # show it as a pass.
        if mismatches:
            result = "FAILED: bytes differ"
        elif provenance_problems:
            result = "FAILED: right bytes, wrong provenance"
        else:
            result = "PASSED"
        record = {
            "type": "verification",
            "mode": s["mode"],
            "patch": patch_digest,
            "vindex": s["vindex"],
            "vindex_tensors": {t: b["sha256"] for t, b in vindex["tensors"].items()},
            "route": n.RATIONAL,
            "elements_compared": compared,
            "mismatches": len(mismatches),
            "bytes_match": not mismatches,
            "provenance_problems": provenance_problems,
            "result": result,
        }
        evidence = self.store.put(record)
        if mismatches:
            preview = "; ".join(
                f"{t} ({r}, {c}) expected {n.bf16_to_hex(w)} found {n.bf16_to_hex(h)}"
                for t, r, c, w, h in mismatches[:PREVIEW]
            )
            raise VerifyFailed(
                f"VERIFY FAILED: {len(mismatches)} of {compared} elements differ from the requested "
                f"transform: {preview} (evidence {evidence[:SHORT]})"
            )
        lines = [
            f"  {compared} elements compared bit for bit, recomputed by route {n.RATIONAL}",
        ]
        if s["mode"] == MODE_EXACT:
            return [
                f"VERIFIED EXACT: {s['vindex']} holds the bytes of patch {s['patch']} applied to "
                f"{patch['base_model']}",
                *[f"  {line}" for line in checks],
                *lines,
                "  (a statement about bytes: any vindex with these bytes passes, however it was built)",
                f"  evidence {evidence[:SHORT]}",
            ]
        problems = provenance_problems
        if problems:
            raise VerifyFailed(
                f"VERIFY PROVENANCE FAILED: {s['vindex']} has the right bytes, but "
                + "; ".join(problems)
            )
        return [
            f"VERIFIED PROVENANCE: {s['vindex']} was compiled by patch {s['patch']} from "
            f"{patch['base_model']}, and holds its exact bytes",
            *[f"  {line}" for line in checks],
            *lines,
            "  the vindex's record and the sealed patch name each other; interventions and base match",
            "  (the records are checked for consistency; in this lab they are not signed)",
            f"  evidence {evidence[:SHORT]}",
        ]
