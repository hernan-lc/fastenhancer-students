#!/usr/bin/env bash
set -euo pipefail
source scripts/iter2/env.sh
FASE_A_DIR="$c" "$v" scripts/fase_a/teacher.py >"$a/teacher-room.log"
"$v" -m scripts.iter_final.teacher p232 >"$a/teacher-p232.log"
"$p" -m scripts.iter2.bank vi >"$a/vi.log"
