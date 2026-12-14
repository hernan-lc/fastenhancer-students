#!/usr/bin/env bash
set -euo pipefail
source scripts/v7/env.sh
name=$1
count=${2:-6}
[[ "$name" =~ ^medium-(mix|teacher|blend|edge)-[0-9]+(-pad)?$ ]]
cp "$V/work/$name.pth" "$V/"
python scripts/v6/convert.py "$name" >"$V/work/$name-export.log" 2>&1
python scripts/v6/check.py "$name" >"$V/work/$name-check.log" 2>&1 &
pids=($!)
for ((i=0;i<count;i++)); do
    python scripts/v6/measure.py "$name" "$count" "$i" &
    pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done
python scripts/v6/measure.py "$name" "$count" -1
