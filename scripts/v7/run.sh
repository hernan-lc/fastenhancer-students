#!/usr/bin/env bash
set -euo pipefail
export STUDENT_V7_OUT="${STUDENT_V7_OUT:-student-v7-$(date -u +%Y%m%dT%H%M%SZ)}"
source scripts/v7/env.sh
mkdir "$V"
mkdir "$V"/{work,metrics,screen,audio}
echo "$V"
python scripts/v7/inherit.py
python scripts/v7/train.py prepare mix teacher > "$V/work/train.log"
python scripts/v7/train.py prepare_edges edge > "$V/work/edge.log"
python scripts/v7/blend.py 1 medium-mix-64 35 medium
python scripts/v7/blend.py 2 medium-mix-192 50 medium
python scripts/v7/blend.py 3 medium-mix-192 25 medium-div2
python scripts/v7/blend.py 4 medium-edge-64 60 medium-div2
python scripts/v7/blend.py 5 medium-edge-64 80 medium-div2
python scripts/v7/probe.py medium-mix-{64,192,384,640} medium-teacher-192 medium-edge-{64,192} medium-blend-{1,2,3}
python scripts/v7/focus.py medium-blend-4 medium-blend-5 medium-edge-192 medium-mix-640
python scripts/v7/grid.py
python scripts/v7/headroom.py medium-mix-192
python scripts/v7/headroom.py medium-edge-64
python scripts/v7/headroom.py medium-teacher-192
python scripts/v7/headroom.py medium-blend-9
candidates=(medium-mix-192 medium-edge-64-pad medium-teacher-192-pad medium-blend-9-pad)
for name in "${candidates[@]}"; do
    bash scripts/v7/validate.sh "$name"
done
taskset -c 7 python scripts/v6/timing.py "${candidates[@]}" > "$V/work/timing.log"
python scripts/v7/report.py "${candidates[@]}"
python -m unittest discover -s tests -v > "$V/tests.log" 2>&1
python scripts/v7/bundle.py "${candidates[@]}"
python scripts/v7/audit.py
