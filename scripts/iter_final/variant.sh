#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=""
p="$HOME/nnnoiseless-train-venv/bin/python"
a="${FASE_A_DIR:?}"
name="mix${1:?percentage of mixed}"
"$p" -m scripts.iter_final.blend "$1"
"$p" -m scripts.iter_final.export "$name" >"$a/$name-export.log" 2>&1
"$p" -m scripts.iter_final.evaluate "$name" --jobs "${2:-6}" >"$a/$name-eval.log"
