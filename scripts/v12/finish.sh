#!/usr/bin/env bash
set -euo pipefail
source scripts/v12/env.sh
name=large-direct-992
bash scripts/v12/validate.sh "$name" >"$V/work/$name-validation.log" 2>&1
python scripts/v12/compare.py
python scripts/v12/examples.py large "$name"
taskset -c 7 python scripts/v12/timing.py
python scripts/v12/sensitivity.py
python scripts/v12/extremes.py
