#!/usr/bin/env bash
set -euo pipefail
source scripts/v12/env.sh
name=$1
[[ "$name" == large || "$name" == large-direct-992 || "$name" == medium-direct-1984 ]]
if [[ "$name" != large ]]; then cp "$V/work/$name.pth" "$V/"; fi
python scripts/v6/convert.py "$name" >"$V/work/$name-export.log" 2>&1
if [[ "$name" == large* || "${FFT64:-0}" == 1 ]]; then
python - "$name" <<'PY'
import sys
import onnx
from scripts.v8.precision import double_fft, root
name = sys.argv[1]
graph = double_fft(name)
onnx.save(graph, root/(name+".onnx"))
PY
fi
pids=()
python scripts/v12/fit.py "$name" &
pids+=($!)
python scripts/v6/check.py "$name" >"$V/work/$name-check.log" 2>&1 &
pids+=($!)
for i in {0..4}; do
    python scripts/v6/measure.py "$name" 5 "$i" &
    pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done
python scripts/v6/measure.py "$name" 5 -1
python scripts/v10/regions.py "$name"
taskset -c 7 python scripts/v6/timing.py "$name"
python - "$V/metrics/$name.cpu.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
assert r["strict_parity"] and (r["hop"], r["delay"]) == ((200, 824) if "large" in sys.argv[1].split("/")[-1] else (320, 704))
PY
