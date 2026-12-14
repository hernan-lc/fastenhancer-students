#!/usr/bin/env bash
set -euo pipefail
source scripts/iter2/env.sh
tag="${1:?state name}"
export CUDA_VISIBLE_DEVICES=""
cp "$c/$tag.pth" "$a/$tag.pth"
"$p" -m scripts.iter2.export export "$tag" >"$a/$tag-export.log" 2>&1
"$p" -m scripts.iter2.bank "$tag" "${2:-6}" >"$a/$tag.log"
