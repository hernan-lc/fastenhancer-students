#!/usr/bin/env bash
set -euo pipefail
export STUDENT_V11_OUT="${STUDENT_V11_OUT:-student-v11-$(date -u +%Y%m%dT%H%M%SZ)}"
source scripts/v11/env.sh
echo "$V"
python scripts/v10/controls.py
python scripts/v11/inherit.py
python scripts/v11/targets.py >"$V/work/targets.log"
python scripts/v11/legacy.py >"$V/work/legacy.log"
python scripts/v10/regions.py vi medium-context-head-128 small
python scripts/v10/train.py dry85 992 >>"$V/work/dry85.log"
bash scripts/v11/experiment.sh
python scripts/v11/fit.py $(cat "$V"/work/*.selected)
python scripts/v11/examples.py $(cat "$V"/work/*.selected)
python -m unittest discover -s tests -v >"$V/tests.log" 2>&1
python scripts/v11/bundle.py $(cat "$V"/work/*.selected)
