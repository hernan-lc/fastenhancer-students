#!/usr/bin/env bash
set -euo pipefail
export STUDENT_V6_OUT="${STUDENT_V6_OUT:-student-v6-$(date -u +%Y%m%dT%H%M%SZ)}"
source scripts/v6/env.sh
mkdir "$V"
mkdir "$V"/{metrics,audio,work,screen}
echo "$V"
python scripts/v6/audit.py --copy
python scripts/v6/convert.py medium large >"$V/work/export.log" 2>&1

validate() {
    bash scripts/v6/shards.sh large 4 >"$V/work/large.log" 2>&1 &
    local large_pid=$!
    bash scripts/v6/shards.sh medium 2 >"$V/work/medium.log" 2>&1 &
    local medium_pid=$!
    for n in tiny base small; do
        bash scripts/v6/shards.sh "$n" 1 >"$V/work/$n.log" 2>&1
    done
    wait "$medium_pid"
    wait "$large_pid"
}
validate &
validation=$!
"$HOME/repos/voice-isolator/.venv/bin/python" scripts/v6/teacher.py >"$V/work/vi.log" 2>&1
python scripts/v6/screen.py vi >"$V/work/score.log" 2>&1
python scripts/v6/check.py large medium tiny base small >"$V/work/check.log" 2>&1 &
parity=$!
for n in medium large; do
    python scripts/v6/adapt.py "$n" >"$V/work/$n-fit.log" 2>&1
    if [[ "$n" == medium ]]; then
        python scripts/v6/screen.py medium medium-{16,48,128} >"$V/work/medium-screen.log" 2>&1
    else
        python scripts/v6/screen.py large-{16,48} >"$V/work/large-screen.log" 2>&1
    fi
done
python scripts/v6/blend.py
python scripts/v6/screen.py medium-div{8,4,2} >"$V/work/blend.log" 2>&1
python scripts/v6/phase.py >"$V/work/phase.log" 2>&1
wait "$validation"
wait "$parity"
for n in medium-div8 medium-div2; do
    cp "$V/work/$n.pth" "$V/"
    python scripts/v6/convert.py "$n" >"$V/work/$n-export.log" 2>&1
    python scripts/v6/check.py "$n" >"$V/work/$n-check.log" 2>&1 &
    check_pid=$!
    bash scripts/v6/shards.sh "$n" 4 >"$V/work/$n.log" 2>&1
    wait "$check_pid"
done
python scripts/v6/clean.py >"$V/work/clean.log" 2>&1
python scripts/v6/diagnose.py large >"$V/work/diagnose.log" 2>&1
taskset -c 7 python scripts/v6/timing.py tiny base small medium large medium-div8 medium-div2 >"$V/work/timing.log"
python scripts/v6/results.py
python -m unittest discover -s tests -v >"$V/tests.log" 2>&1
python scripts/v6/bundle.py
