#!/usr/bin/env bash
set -euo pipefail
export STUDENT_V8_OUT="${STUDENT_V8_OUT:-student-v8-$(date -u +%Y%m%dT%H%M%SZ)}"
source scripts/v8/env.sh
mkdir "$V"
mkdir "$V"/{work,metrics,screen,audio,targets}
echo "$V"
python scripts/v8/inherit.py
python scripts/v8/data.py >"$V/work/data.log"
python scripts/v8/train.py wave spec >"$V/work/train.log"
python scripts/v8/train.py guard >"$V/work/guard.log"
python scripts/v8/screen.py medium-wave-384 medium-spec-{64,128,384,960,1536,1984} medium-guard-{64,128,192}
python scripts/v8/large.py
python scripts/v8/precision.py
candidates=(medium-wave-384 medium-spec-128 medium-spec-384 medium-spec-1984 medium-guard-64 medium-guard-448)
for name in "${candidates[@]}"; do
    bash scripts/v8/validate.sh "$name"
done
taskset -c 7 python scripts/v6/timing.py "${candidates[@]}" >"$V/work/timing.log"
python scripts/v8/report.py "${candidates[@]}"
python -m unittest discover -s tests -v >"$V/tests.log" 2>&1
python scripts/v8/bundle.py "${candidates[@]}"
python scripts/v8/audit.py
