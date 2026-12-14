#!/usr/bin/env bash
set -euo pipefail
source scripts/v12/env.sh
name=medium-direct-1984
python scripts/v12/extra.py >>"$V/work/extra.jsonl" 2>>"$V/work/extra.err"
if ! bash scripts/v12/validate.sh "$name" >"$V/work/$name-validation.log" 2>&1; then
    python -c 'import sys,json; assert not json.load(open(sys.argv[1]))["strict_parity"]' "$V/metrics/$name.cpu.json"
    cp "$V/metrics/$name.cpu.json" "$V/work/$name-fp32.json"
    FFT64=1 bash scripts/v12/validate.sh "$name" >"$V/work/$name-fft64-validation.log" 2>&1
fi
python scripts/v12/examples.py "$name"
python scripts/v12/compare.py
taskset -c 7 python scripts/v12/timing.py "$name"
