#!/usr/bin/env bash
set -euo pipefail
export STUDENT_V9_OUT="${STUDENT_V9_OUT:-student-v9-$(date -u +%Y%m%dT%H%M%SZ)}"
[[ ! -e "$HOME/artifacts/$STUDENT_V9_OUT" ]] || exit 1
source scripts/v9/env.sh
echo "$V"
python scripts/v9/inherit.py
for recipe in balanced spec; do
    python scripts/v9/train.py "$recipe" 128 >>"$V/work/$recipe.log"
done
python scripts/v9/pauses.py
python scripts/v9/train.py balanced 992 >>"$V/work/balanced.log"
python scripts/v9/reset.py >>"$V/work/reset.log"
python scripts/v9/peaks.py >>"$V/work/peaks.log"
python scripts/v9/head.py >>"$V/work/head.log"
python scripts/v8/screen.py medium-balanced-{32,64,128,384,640,992} medium-spec-128 medium-reset-128 medium-peaks-{64,128,192} medium-head-128
candidates=(medium-context-balanced-128 medium-context-spec-128 medium-context-balanced-384 medium-context-balanced-640 medium-context-balanced-992 medium-context-peaks-192 medium-context-head-128)
for name in "${candidates[@]}"; do
    bash scripts/v9/validate.sh "$name"
done
bash scripts/v9/fft.sh medium-context-balanced-128
candidates+=(medium-context-balanced-128-fft64)
cp "$V/medium.onnx" "$V/medium-public-v9-run.onnx"
taskset -c 7 python scripts/v6/timing.py medium-public-v9-run medium-context-head-128 medium-context-peaks-192 medium-context-balanced-{128-fft64,128,384,640,992} medium-context-spec-128 >"$V/work/timing.log"
python scripts/v9/edges.py "${candidates[@]}"
python scripts/v9/report.py "${candidates[@]}"
python -m unittest discover -s tests -v >"$V/tests.log" 2>&1
python scripts/v9/bundle.py "${candidates[@]}"
python scripts/v9/audit.py
