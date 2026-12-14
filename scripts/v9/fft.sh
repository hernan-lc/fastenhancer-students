#!/usr/bin/env bash
set -euo pipefail
source scripts/v9/env.sh
name=$1
[[ "$name" =~ ^medium-context-(spec|balanced)-[0-9]+$ ]]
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
bash scripts/v9/measure.sh "$name-fft64"
