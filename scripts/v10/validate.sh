#!/usr/bin/env bash
set -euo pipefail
source scripts/v10/env.sh
name=$1
[[ "$name" =~ ^medium-[a-z0-9]+-[0-9]+$ ]]
cp "$V/work/$name.pth" "$V/"
python scripts/v6/convert.py "$name" >"$V/work/$name-export.log" 2>&1
python scripts/v6/check.py "$name" >"$V/work/$name-check.log" 2>&1 &
pids=($!)
for i in {0..4}; do
    python scripts/v6/measure.py "$name" 5 "$i" &
    pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done
python scripts/v6/measure.py "$name" 5 -1
