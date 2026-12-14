#!/usr/bin/env bash
# From the root of astra/student-v3. Use the pre-existing Python environments.
set -euo pipefail
export PATH=$HOME/nnnoiseless-train-venv/bin:$PATH PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=.:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
A=$HOME/artifacts/student-v3
VI=$HOME/repos/voice-isolator/.venv/bin/python
mkdir -p "$A"/{audio,metrics,work}
if [[ ! -f "$A/work/small/00500.pth" ]]; then
    curl -fLsS https://github.com/aask1357/fastenhancer/releases/download/ckpt-v1.0.0-48khz/fastenhancer_s.zip -o "$A/work/s.zip"
    unzip -n "$A/work/s.zip" 00500.pth config.yaml -d "$A/work/small"
fi
if [[ "${1:-all}" == all ]]; then
    "$VI" scripts/v3/teacher.py probe
    python scripts/v3/generate.py
    python scripts/v3/index.py old
    python scripts/v3/replay.py
    python scripts/v3/validation_index.py
    python scripts/v3/audit.py
    python scripts/v3/baselines.py
    names='tiny-pub tiny-v2 base-pub base-v2 small-pub'
    python scripts/v3/bench.py $names
    python scripts/v3/eval.py $names
    "$VI" scripts/v3/teacher.py label
fi
[[ -f "$A/work/teacher/distill_016383.wav" ]]
grep -q replay_max_abs "$A/old.jsonl"
python scripts/v3/index.py new
"$VI" scripts/v3/teacher_valid.py
python scripts/v3/fit.py 3
if [[ "${1:-all}" != external_bench ]]; then bash scripts/v3/check.sh; fi
python scripts/v3/restore.py
python scripts/v3/bench.py tiny-hybrid-1-half-bn tiny-hybrid-3-half-bn base-hybrid-1-half-bn base-hybrid-3-half-bn
python scripts/v3/eval.py $(for p in "$A"/work/*-{copy,hybrid}-*.pth; do basename "$p" .pth; done)
if [[ "${1:-all}" != external_bench ]]; then
    python scripts/v3/memory.py
    python scripts/v3/deliver.py
fi
