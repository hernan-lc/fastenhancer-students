#!/usr/bin/env bash
set -euo pipefail
a="${FASE_A_DIR:?}"
p="$HOME/nnnoiseless-train-venv/bin/python"
v="$HOME/repos/voice-isolator/.venv/bin/python"
"$v" -m scripts.iter_final.teacher p232 >"$a/teacher-p232.log"
"$p" -m scripts.iter_final.evaluate vi --which p232 >>"$a/vi-eval.log"
"$p" -m scripts.iter_final.train >"$a/mixed.log"
export CUDA_VISIBLE_DEVICES=""
"$p" -m scripts.iter_final.export mixed >"$a/mixed-export.log" 2>&1
"$p" -m scripts.iter_final.evaluate mixed --jobs 6 >"$a/mixed-eval.log"
