#!/usr/bin/env bash
set -euo pipefail
source scripts/v11/env.sh
models=(medium-dry85-992 medium-direct-992 small-direct-992 small-dry85-992)
pids=()
for name in "${models[@]}"; do
    if [[ "$name" != medium-dry85-992 ]]; then
        python scripts/v11/train.py "${name%%-*}" "$(cut -d- -f2 <<<"$name")" >>"$V/work/${name%-992}.log"
    fi
    bash scripts/v11/validate.sh "$name" >"$V/work/$name-validate.log" 2>&1 &
    pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done
selected=()
for name in "${models[@]}"; do selected+=("$(cat "$V/work/$name.selected")"); done
taskset -c 7 python scripts/v6/timing.py small medium-context-head-128 "${selected[@]}" >"$V/work/timing.log"
python scripts/v10/report.py medium-t50-992-fft64 "${selected[@]}"
python scripts/v11/compare.py "${selected[@]}"
