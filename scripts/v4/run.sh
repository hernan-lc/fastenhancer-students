#!/usr/bin/env bash
# Reproduce from the root of astra/student-v4 with the existing T4 environment.
set -euo pipefail
export PATH="$HOME/nnnoiseless-train-venv/bin:$PATH"
export PYTHONPATH=.:scripts:scripts/v3 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export STUDENT_V4_OUT="${STUDENT_V4_OUT:-student-v4-$(date -u +%Y%m%d-%H%M%S)}"
[[ "$STUDENT_V4_OUT" =~ ^student-v4-[a-zA-Z0-9_-]+$ ]]
A="$HOME/artifacts/$STUDENT_V4_OUT"
mkdir "$A"
mkdir "$A"/{work,audio,metrics}
python scripts/v4/pairs.py
python scripts/v4/validate.py
python -m unittest discover -s tests -v > "$A/tests.log" 2>&1
for stage in grid adapt blocks mix refine anchor localbn tiny small; do
    python -u "scripts/v4/$stage.py" | tee "$A/$stage.log"
done
refs=(tiny-v2 tiny-v3 base-v2 base-v3 small-pub small-v3)
candidates=(tiny-mix50-9 tiny-rf50 tiny-shift-enc tiny-shift-enc75
            base-a2-bn base-rf base-rf150 small-a4-cal small-a4-partial50 small-cal-enc)
python scripts/v4/deploy.py export "${candidates[@]}" > "$A/export.log" 2>&1
printf '%s\n' "${refs[@]}" "${candidates[@]}" | xargs -n1 -P6 python scripts/v4/stream.py
python scripts/v4/check.py
chosen=(tiny-rf50 base-rf small-cal-enc)
taskset -c 7 python scripts/v4/deploy.py bench "${chosen[@]}"
python scripts/v4/stats.py
python scripts/v4/package.py "${chosen[@]}"
