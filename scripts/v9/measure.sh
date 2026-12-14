#!/usr/bin/env bash
set -euo pipefail
source scripts/v9/env.sh
name=$1
count=${2:-6}
python scripts/v6/check.py "$name" >"$V/work/$name-check.log" 2>&1 &
pids=($!)
for ((i=0;i<count;i++)); do
    python scripts/v6/measure.py "$name" "$count" "$i" &
    pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done
python scripts/v6/measure.py "$name" "$count" -1
