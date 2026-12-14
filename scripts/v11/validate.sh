#!/usr/bin/env bash
set -euo pipefail
source scripts/v11/env.sh
name=$1
[[ "$name" =~ ^(medium|small)-(direct|dry85)-992$ ]]
cp "$V/work/$name.pth" "$V/"
python scripts/v6/convert.py "$name" >"$V/work/$name-export.log" 2>&1
python scripts/v6/check.py "$name" >"$V/work/$name-check.log" 2>&1
if ! python -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["strict_parity"])' "$V/metrics/$name.cpu.json"; then
python - "$name" <<'PY'
import json
import sys
from scripts.v8.precision import test, metrics, root
from shutil import copyfile

name = sys.argv[1]
test(name)
results = json.loads((metrics / f"{name}-fft64.json").read_text())
if len(results) != 65 or any(r["rms"] >= 1e-5 or r["max_abs"] >= 1e-3 for r in results.values()):
    sys.exit("Precision diagnostic failed")
copyfile(root / f"{name}.pth", root / f"work/{name}-fft64.pth")
copyfile(root / f"{name}.pth", root / f"{name}-fft64.pth")
copyfile(root / f"work/{name}-fft64.onnx", root / f"{name}-fft64.onnx")
PY
name=$name-fft64
    python scripts/v6/check.py "$name" >"$V/work/$name-check.log" 2>&1
fi
python -c 'import json,sys; assert json.load(open(sys.argv[1]))["strict_parity"]' "$V/metrics/$name.cpu.json"
pids=()
for i in {0..4}; do
    python scripts/v6/measure.py "$name" 5 "$i" &
    pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done
python scripts/v6/measure.py "$name" 5 -1
python scripts/v10/regions.py "$name"
echo "$name" >"$V/work/$1.selected"
