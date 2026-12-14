#!/usr/bin/env bash
set -euo pipefail
# Usage: evaluate_candidate_dev.sh NAME CHECKPOINT [CONFIG]
NAME="$1"
CK="$2"
CFG="${3:-configs/fastenhancer_48khz/t_v2_distill_highlr.yaml}"
PY=/home/ubuntu/nnnoiseless-train-venv/bin/python
RES=/home/ubuntu/datasets/v2/results
cd /home/ubuntu/repos/fastenhancer-v2
PYTHONPATH=.:scripts "$PY" scripts/evaluate_multitarget.py \
  --config "$CFG" --checkpoint "$CK" \
  --root /home/ubuntu/datasets/v2/generated_mt --split valid \
  --out "$RES/mt-$NAME-valid.jsonl" --device cuda >/dev/null 2>&1
PYTHONPATH=.:scripts "$PY" scripts/evaluate_multitarget.py \
  --config "$CFG" --checkpoint "$CK" \
  --root /home/ubuntu/datasets/v2/generated_edges --split valid \
  --out "$RES/mtedge-$NAME-valid.jsonl" --device cuda >/dev/null 2>&1
PYTHONPATH=. "$PY" scripts/evaluate_pairs.py \
  --config "$CFG" --checkpoint "$CK" \
  --clean-dir /home/ubuntu/datasets/v2/processed/eval/voicebank-demand-dev-p232-48k/clean_testset_wav \
  --noisy-dir /home/ubuntu/datasets/v2/processed/eval/voicebank-demand-dev-p232-48k/noisy_testset_wav \
  --out "$RES/$NAME-vbd-dev-p232.jsonl" --device cuda >/dev/null 2>&1
python3 - "$NAME" <<'PY'
import json,sys
n=sys.argv[1]; res='/home/ubuntu/datasets/v2/results'
m=json.loads(open(f'{res}/mt-{n}-valid.jsonl').readline())['summary']
v=json.loads(open(f'{res}/{n}-vbd-dev-p232.jsonl').readline())['summary']
print(n,'P/E/D',*(round(m['paired_mean_si_sdr_'+k],2) for k in ['preserve','early','dry']),'noiseerr',round(m['noise_edge_mean_err_rms'],5),'vbd',round(v['mean_si_sdr'],3))
PY
