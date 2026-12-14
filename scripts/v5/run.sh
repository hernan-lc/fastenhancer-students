#!/usr/bin/env bash
set -euo pipefail
export STUDENT_V5_OUT="${STUDENT_V5_OUT:-student-v5-$(date -u +%Y%m%d-%H%M%S)}"
source scripts/v5/env.sh
mkdir "$O"
mkdir -p "$O"/{audio,work,metrics,screen/metrics}
python scripts/v5/run_model.py audit
python scripts/v5/link.py
python -m unittest discover -s tests -v > "$O/tests.log" 2>&1
for stage in search selective projection fit compensate; do
    python -u "scripts/v5/$stage.py" > "$O/$stage.log" 2>&1
    if [[ "$stage" == fit ]]; then
        python -u scripts/v5/fit.py local > "$O/local.log" 2>&1
    fi
done
shortlist=(tiny-half-enc base-comp small-front-dec small-cal-nodec)
printf '%s\n' tiny-pub base-pub "${shortlist[@]}" | xargs -P5 -n1 python scripts/v5/run_model.py stream > "$O/stream.log" 2>&1
taskset -c 7 python scripts/v5/run_model.py bench "${shortlist[@]}" > "$O/cpu.log" 2>&1
python scripts/v5/invariants.py > "$O/invariants.log"
python scripts/v5/verify.py
python scripts/v5/bundle.py tiny-half-enc base-comp small-front-dec
