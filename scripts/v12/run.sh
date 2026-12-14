#!/usr/bin/env bash
set -euo pipefail
export STUDENT_V12_OUT="${STUDENT_V12_OUT:-student-v12-$(date -u +%Y%m%dT%H%M%SZ)}"
source scripts/v12/env.sh
python scripts/v12/inherit.py
bash scripts/v12/validate.sh large >"$V/work/start.log" 2>&1 &
start=$!
python scripts/v12/train.py 8 >>"$V/work/train8.jsonl" 2>>"$V/work/train8.err"
wait "$start"
bash scripts/v12/finish.sh
