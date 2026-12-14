#!/usr/bin/env bash
set -eu
A=$HOME/artifacts/student-v3
for epoch in 1 3; do
    until [[ -f "$A/work/small-hybrid-$epoch.pth" ]]; do sleep 3; done
    sleep 1
    names=$(python scripts/v3/variants.py "$epoch")
    echo "$names"
    python scripts/v3/bench.py $names
done
