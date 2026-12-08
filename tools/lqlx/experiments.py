#!/usr/bin/env python3
"""E1 and E2 on the synthetic fixture. Writes one JSON results file.

    experiments.py OUT.json

E1 asks whether a feature's derivation is reproducible, and what it has to
pin to be so. E2 asks whether a structured edit compiles to exactly the
requested BF16 bits, including where one f32 delta per element cannot.
"""

import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from lqlx import engine, features, fixture  # noqa: E402
from lqlx import numerics as n  # noqa: E402

PROGRAM = os.path.join(HERE, "programs", "first.lql")
ROWS, COLS = fixture.HIDDEN, fixture.INTERMEDIATE
POPULATIONS = (fixture.PLANE, fixture.POSITIVE, fixture.NEGATIVE)
PERMUTATIONS = 20
HASH_SEEDS = ("0", "1", "12345")


def run_program(root):
    engine.init_fixture(root)
    session = engine.Session(root)
    with open(PROGRAM, encoding="utf-8") as handle:
        session.run(handle.read())
    refs = session.store.refs()
    model = session.store.load_model("synthetic-no-copying")
    return {
        "feature_artifact": refs["features"]["copying"],
        "patch_artifact": refs["patches"]["remove-copying"],
        "model_tensor_sha256": model["tensors"][fixture.TENSOR]["sha256"],
    }


def differing(a, b):
    return sum(1 for x, y in zip(a, b) if n.f64_to_hex(x) != n.f64_to_hex(y))


def e1():
    with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
        identities = [run_program(first), run_program(second)]
    child = (
        "import json,sys,tempfile; sys.path.insert(0, sys.argv[1]); import experiments as e\n"
        "with tempfile.TemporaryDirectory() as d: print(json.dumps(e.run_program(d)))"
    )
    across_processes = []
    for seed in HASH_SEEDS:
        env = dict(os.environ, PYTHONHASHSEED=seed)
        out = subprocess.run(
            [sys.executable, "-c", child, HERE], env=env, capture_output=True, text=True, check=True
        )
        across_processes.append(json.loads(out.stdout))

    _, capture, _ = fixture.build()
    rows = [
        {**row, "planes": {k: [n.hex_to_f64(x) for x in v] for k, v in row["planes"].items()}}
        for row in capture["rows"]
    ]
    weights = [n.hex_to_bf16(x) for x in fixture.build()[0]["tensors"][fixture.TENSOR]["bf16"]]
    canonical, _ = features.derive(rows, *POPULATIONS)
    exact = features.derive_exact_rational(rows, *POPULATIONS)
    columns = sorted(
        sorted(
            range(COLS),
            key=lambda j: (-abs(n.column_projection(weights, ROWS, COLS, canonical, j)), j),
        )[:8]
    )

    def compiled(u):
        return n.remove_direction(weights, ROWS, COLS, u, 2.0, columns, n.PROFILE_RNE1)

    reference = compiled(canonical)
    by_id_same = 0
    file_order = {"directions_differing": 0, "max_components_differing": 0, "outputs_differing": 0}
    for seed in range(PERMUTATIONS):
        permuted = features.shuffled(rows, seed + 1)
        by_id, _ = features.derive(permuted, *POPULATIONS)
        by_id_same += differing(by_id, canonical) == 0
        unpinned, _ = features.derive(permuted, *POPULATIONS, order="file")
        components = differing(unpinned, canonical)
        file_order["directions_differing"] += components > 0
        file_order["max_components_differing"] = max(
            file_order["max_components_differing"], components
        )
        file_order["outputs_differing"] += compiled(unpinned) != reference
    return {
        "question": "is a feature derivation reproducible, and what must it pin?",
        "same_process_two_roots_identical": identities[0] == identities[1],
        "across_processes_identical": all(x == identities[0] for x in across_processes),
        "hash_seeds_tried": list(HASH_SEEDS),
        "identity": identities[0],
        "capture_row_permutations": PERMUTATIONS,
        "pinned_order_same_direction_bytes": by_id_same,
        "unpinned_order": file_order,
        "sequential_vs_exact_rational": {
            "components_differing": differing(canonical, exact),
            "of": len(canonical),
            "compiled_output_differs": compiled(exact) != reference,
        },
    }


def e2():
    model, _, facts = fixture.build()
    weights = [n.hex_to_bf16(x) for x in model["tensors"][fixture.TENSOR]["bf16"]]
    with tempfile.TemporaryDirectory() as root:
        run_program(root)
        store = engine.Store(root)
        compiled = store.load_model("synthetic-no-copying")["tensors"][fixture.TENSOR]["bits"]
        patch = store.get(store.resolve("patches", "remove-copying"))
        item = store.get(patch["interventions"][0])
        feature = store.get(item["feature"])
        u = [n.hex_to_f64(x) for x in feature["u"]]
        args = (weights, ROWS, COLS, u, n.hex_to_f64(item["alpha"]), item["columns"], item["numerics"])
        native = n.remove_direction(*args, route=n.NATIVE)
        rational = n.remove_direction(*args, route=n.RATIONAL)

        changed = [i for i, (a, b) in enumerate(zip(weights, compiled)) if a != b]
        inexpressible = [i for i in changed if n.f32_delta_for(weights[i], compiled[i]) is None]
        nearest_only = []
        for i in changed:
            old, new = n.bf16_to_f64(weights[i]), n.bf16_to_f64(compiled[i])
            if n._to_bf16_rational(old + n._f32(new - old), n.PROFILE_RNE1) != compiled[i]:
                nearest_only.append(i)

        session = engine.Session(root)
        delta_refusal = None
        try:
            session.run(
                "USE MODEL 'synthetic-bf16'; BEGIN PATCH 'as-deltas';"
                " REMOVE DIRECTION 'copying' FROM mlp.down_proj AT LAYER 0 TOP 8 WRITERS SCALE 2.0"
                " NUMERICS 'f64-seq-rne1/v1';"
                " COMPILE CURRENT INTO VINDEX 'as-deltas' ENCODING F32_DELTA; END PATCH;"
            )
        except engine.LqlxError as error:
            delta_refusal = str(error)
        delta_output_written = os.path.exists(store.model_dir("as-deltas"))

        def tamper(name, mutate):
            """Copy the compiled vindex, change its bits, re-hash it, and verify."""
            source = store.load_model("synthetic-no-copying")
            bits = list(source["tensors"][fixture.TENSOR]["bits"])
            mutate(bits)
            body = {
                "shape": [ROWS, COLS],
                "bf16": [n.bf16_to_hex(b) for b in bits],
                "sha256": n.tensor_sha256(bits),
            }
            os.makedirs(store.model_dir(name))
            engine._write_json(
                os.path.join(store.model_dir(name), engine.MODEL_JSON),
                {**{k: v for k, v in source.items() if k != "tensors"}, "name": name,
                 "tensors": {fixture.TENSOR: body}},
            )
            try:
                engine.Session(root).run(f"VERIFY PATCH 'remove-copying' AGAINST VINDEX '{name}' EXACT;")
                return "ACCEPTED"
            except engine.VerifyFailed as error:
                return str(error).split(" (evidence")[0]

        planted = facts["planted_element"][0] * COLS + facts["planted_element"][1]

        def flip_lowest_bit(bits):
            bits[changed[0]] ^= 1

        def zero_the_planted_element(bits):
            bits[planted] = 0

        def revert_one_column(bits):
            j = item["columns"][0]
            for r in range(ROWS):
                bits[r * COLS + j] = weights[r * COLS + j]

        faults = {
            "one_bit_flipped": tamper("fault-bit", flip_lowest_bit),
            "planted_element_zeroed": tamper("fault-zero", zero_the_planted_element),
            "one_column_left_unedited": tamper("fault-column", revert_one_column),
        }
        return {
            "question": "does a structured edit compile to exactly the requested BF16 bits?",
            "elements_changed": len(changed),
            "routes_agree": native == rational,
            "compiled_equals_native_route": compiled == native,
            "planted_element": facts["planted_element"],
            "planted_base_bits": n.bf16_to_hex(weights[planted]),
            "planted_result_bits": n.bf16_to_hex(compiled[planted]),
            "planted_base_value": n.bf16_to_f64(weights[planted]),
            "planted_result_value": n.bf16_to_f64(compiled[planted]),
            "no_f32_delta_exists_for": [[i // COLS, i % COLS] for i in inexpressible],
            "nearest_f32_delta_misses_for": [[i // COLS, i % COLS] for i in nearest_only],
            "result_bits_encoding_holds_planted_bits": compiled[planted] == native[planted],
            "f32_delta_encoding": {
                "refused": delta_refusal is not None,
                "message": delta_refusal,
                "output_written": delta_output_written,
            },
            "faults_rejected_by_verify": faults,
        }


def main():
    results = {"fixture_seed": hex(fixture.SEED), "e1": e1(), "e2": e2()}
    text = json.dumps(results, indent=1, sort_keys=True) + "\n"
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w", encoding="utf-8") as handle:
            handle.write(text)
    print(text)


if __name__ == "__main__":
    main()
