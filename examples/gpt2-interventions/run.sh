#!/usr/bin/env bash
# GPT-2 small: change what an induction head READS (value rows, V3-INTERVENE-3)
# and where it LOOKS (key rows, V3-INTERVENE-4), without touching the prompt
# or the weights. See README.md beside this script for what each step shows.
#
#   ./run.sh            # all steps
#   ./run.sh base|value-one|value-five|value-zero|key-one
#
# Needs `larql` and `vindex` on PATH, and python3 for the small summaries.
# The first run encodes GPT-2 from Hugging Face (about 500 MB, once).
set -euo pipefail
cd "$(dirname "$0")"

MODEL="${GPT2_VINDEX:-gpt2.vindex3}"
BACKEND="${LARQL_BACKEND:-reference}"
OUT="out"
mkdir -p "$OUT"
[ -d "$MODEL" ] || vindex encode hf://openai-community/gpt2 --output "$MODEL"

PROMPT="$(cat prompt.tokens)"
N=$(tr ',' '\n' < prompt.tokens | wc -l | tr -d ' ')
SNAKE=17522 RED=2266

# One run: the observation record, the final-position log-probabilities, and
# a three-token greedy continuation.
observe() { # name tokens [extra args…]
  local name=$1 tokens=$2; shift 2
  larql vindex3 observe "$MODEL" --backend "$BACKEND" --tokens "$tokens" \
    --heads --heads-top-k "$N" --record "$OUT/$name.jsonl" --run-id "$name" \
    --logprobs-out "$OUT/$name.lp.json" "$@" > "$OUT/$name.txt" 2>&1
  larql vindex3 observe "$MODEL" --backend "$BACKEND" --tokens "$tokens" \
    --record /dev/null --run-id "$name-generate" --generate 3 "$@" \
    | grep 'generated ids' | sed "s/^ */$name: /"
}

# L5H5's attention from the last position to positions 5 (" snake") and 7 (" rice").
summary() { # name
  python3 - "$OUT/$1" "$SNAKE" "$RED" <<'PY'
import json, math, sys
base, snake, red = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
lp = json.load(open(base + ".lp.json"))["logprobs"]
last, w = None, {}
for line in open(base + ".jsonl"):
    e = json.loads(line)
    if e.get("kind") == "head_write" and e["layer"] == 5 and e["head"] == 5:
        last, w = e["position"], {s["position"]: s["weight"] for s in e["sources"]}
print(f"  p(snake)={math.exp(lp[snake]):.4f}  p(red)={math.exp(lp[red]):.4f}  "
      f"L5H5 attention: snake {w.get(5, 0):.3f}, rice {w.get(7, 0):.3f}")
PY
}

capture() { # name tokens flag addresses
  larql vindex3 observe "$MODEL" --backend "$BACKEND" --tokens "$2" --record /dev/null \
    --run-id "$1" "--capture-$3" "$4" "--capture-$3-out" "$1.capture.json" > /dev/null 2>&1
}

step() {
  case "$1" in
    base)
      observe base "$PROMPT"; summary base ;;
    value-one|value-five)
      capture donor-value "$(cat donor-value.tokens)" values 5:5:5,5:1:5,6:9:5,7:10:5,7:2:5
      observe "$1" "$PROMPT" --intervene "$1.json"; summary "$1" ;;
    value-zero)
      python3 -c 'import json; d=json.load(open("value-five.json"))
for e in d["interventions"]: e["kind"]="zero"; e.pop("vector")
json.dump(d, open("value-zero.json", "w"))'
      observe value-zero "$PROMPT" --intervene value-zero.json; summary value-zero ;;
    key-one)
      capture donor-key-erase "$(cat donor-key-erase.tokens)" keys 5:5:5
      capture donor-key-redirect "$(cat donor-key-redirect.tokens)" keys 5:5:7
      observe key-one "$PROMPT" --intervene key-one.json; summary key-one ;;
    *) echo "unknown step $1" >&2; exit 2 ;;
  esac
}

if [ $# -eq 0 ]; then set -- base value-one value-five value-zero key-one; fi
for s in "$@"; do step "$s"; done
