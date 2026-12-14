#!/usr/bin/env bash
set -euo pipefail
export STUDENT_V10_OUT="${STUDENT_V10_OUT:-student-v10-$(date -u +%Y%m%dT%H%M%SZ)}"
source scripts/v10/env.sh
echo "$V"
python scripts/v10/controls.py
models=()
for recipe in t85 t50 t70 dry85 room95; do
    python scripts/v10/train.py "$recipe" 992 >>"$V/work/$recipe.log"
    name=medium-$recipe-992
    models+=("$name")
    bash scripts/v10/validate.sh "$name"
done
python scripts/v10/protect.py >"$V/work/protect.log"
bash scripts/v10/validate.sh medium-protect-192
models+=(medium-protect-192)
python scripts/v10/regions.py
python scripts/v10/regions.py "${models[@]}"
taskset -c 7 "$HOME/repos/voice-isolator/.venv/bin/python" scripts/v10/teacher_time.py >"$V/work/teacher_time.log"
taskset -c 7 python scripts/v6/timing.py small medium-blend-9-pad medium-spec-128 medium-guard-64 medium-context-head-128 "${models[@]}" >"$V/work/timing.log"
bash scripts/v10/fft.sh medium-t50-992
models+=(medium-t50-992-fft64)
bash scripts/v10/fft.sh medium-protect-192
models+=(medium-protect-192-fft64)
python scripts/v10/report.py "${models[@]}"
python -m unittest discover -s tests -v >"$V/tests.log" 2>&1
python scripts/v10/bundle.py "${models[@]}"
