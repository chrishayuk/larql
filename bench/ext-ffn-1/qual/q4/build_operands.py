"""EXT-FFN-1 Q4: zero-write operand file for the provider gates. Seeded, no model.

Every write vector is zero, so no item can change behaviour. Keys are random.
Usage: build_operands.py OUT_DIR
"""
import hashlib, json, pathlib, sys
import numpy as np

SEED, HIDDEN, WIDTH = 20261121, 2560, 10240
ITEMS = [  # id, layer, shape, rho, key index
    ("gate-never", 6, "TH", 1e30, 0),   # N3a: gate exactly zero on every row
    ("t-rho0", 17, "T", 0.0, 1),        # fires when x > 0
    ("th-rho0", 17, "TH", 0.0, 1),      # same key: all gates zero iff x <= 0
    ("l-always", 28, "L", 0.0, 2),      # N3b: add performed on every row
    ("t-rho05", 28, "T", 0.5, 2),
]
out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=False)
rng = np.random.default_rng(SEED)
keys = [(rng.standard_normal(WIDTH) / np.sqrt(WIDTH)).astype("<f4") for _ in range(3)]
def put(name, arr):
    b = arr.tobytes(); (out / name).write_bytes(b)
    return {"file": name, "sha256": "sha256:" + hashlib.sha256(b).hexdigest()}
kf = [put(f"k{i}.f32", k) for i, k in enumerate(keys)]
vf = put("v-zero.f32", np.zeros(HIDDEN, "<f4"))
doc = {"schema": "extffn.qual.operands.v1", "seed": SEED, "hidden": HIDDEN, "width": WIDTH,
       "items": [{"id": i, "layer": l, "shape": s, "rho": r, "m": 1.0, "k": kf[k], "v": vf} for i, l, s, r, k in ITEMS]}
(out / "operands.json").write_text(json.dumps(doc, indent=1))
print("wrote", out / "operands.json")
