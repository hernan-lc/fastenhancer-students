#!/usr/bin/env bash
set -euo pipefail
source scripts/v9/env.sh
name=$1
count=${2:-6}
[[ "$name" =~ ^medium-context-(spec|balanced|peaks|head)-[0-9]+$ ]]
cp "$V/work/${name/context-/}.pth" "$V/work/$name.pth"
cp "$V/work/$name.pth" "$V/"
python scripts/v6/convert.py "$name" >"$V/work/$name-export.log" 2>&1
bash scripts/v9/measure.sh "$name" "$count"
