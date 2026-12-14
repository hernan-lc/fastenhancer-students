#!/usr/bin/env bash
# Run from the repository root with two new directories (output and scratch).
set -euo pipefail
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export FASE_A_DIR="${1:?fresh output directory}" ITER_CACHE="${2:?fresh temporary directory}"
mkdir "$FASE_A_DIR" "$ITER_CACHE"
a="$FASE_A_DIR"
p="$HOME/nnnoiseless-train-venv/bin/python"
v="$HOME/repos/voice-isolator/.venv/bin/python"
"$p" -m scripts.iter_final.bank
FASE_A_DIR="$ITER_CACHE" "$v" scripts/fase_a/teacher.py >"$a/teacher-bank.log"
"$p" -m scripts.iter_final.evaluate input >"$a/input-eval.log"
"$p" -m scripts.iter_final.evaluate vi --which room >"$a/vi-eval.log"
pids=()
for tag in v9 rts dry; do
    "$p" -m scripts.iter_final.evaluate "$tag" >"$a/$tag-eval.log" &
    pids+=("$!")
done
"$v" -m scripts.iter_final.teacher "$p" >"$a/teacher-train.log"
for pid in "${pids[@]}"; do wait "$pid"; done
"$p" -m scripts.iter_final.check
"$p" -m scripts.iter_final.package audit
bash scripts/iter_final/stages.sh
bash scripts/iter_final/variant.sh 90
bash scripts/iter_final/variant.sh 70
export CUDA_VISIBLE_DEVICES=""
taskset -c 7 "$p" -m scripts.iter_final.export timing mixed mix90 mix70
"$p" -m scripts.iter_final.results mixed mix90 mix70 >"$a/summary.log"
"$p" -m scripts.iter_final.report >"$a/INFORME.md"
"$p" -m scripts.iter_final.verify >"$a/verify.log"
"$p" -m scripts.iter_final.package seal
"$p" -m scripts.fase_a.verify hashes
