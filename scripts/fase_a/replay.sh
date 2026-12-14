#!/usr/bin/env bash
# From the root of this checkout, pass a new directory for the independent run.
set -euo pipefail
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export FASE_A_DIR="${1:?Specify a fresh output directory}"
mkdir "$FASE_A_DIR"
p="$HOME/nnnoiseless-train-venv/bin/python"
a="$FASE_A_DIR"
curl -fLsS --retry 2 -o "$a/t_rts0.15.zip" https://github.com/aask1357/fastenhancer/releases/download/ckpt-dereverb-v0.1.0/t_rts0.15.zip
echo "c60e462762dd5b0be6423b2c02b24a7e6d5ff4dcf0b6617eda2ebe384401a2d0  $a/t_rts0.15.zip" | sha256sum --check
"$p" -m scripts.fase_a.official
"$p" -m unittest discover -s tests -p test_fase_a.py -v
"$p" -m scripts.fase_a.audit
"$p" -m scripts.fase_a.train pilot-v9 --stop 150
"$p" -m scripts.fase_a.train pilot-scratch --init scratch --stop 150
"$p" -m scripts.fase_a.evaluate prepare input v9
"$HOME/repos/voice-isolator/.venv/bin/python" scripts/fase_a/teacher.py
"$p" -m scripts.fase_a.evaluate vi
train_arm() {
    local name="$1"
    shift
    "$p" -m scripts.fase_a.train "$name" --seconds 1 --fast "$@"
    "$p" -m scripts.fase_a.export "$name"
    "$p" -m scripts.fase_a.evaluate "$name"
}
train_arm rts
train_arm dry --dry
"$p" -m scripts.fase_a.stats input v9 vi rts dry
"$p" -m scripts.fase_a.verify gate
for arm in joint replace; do
    "$p" -m scripts.fase_a.train "pilot-$arm" --seconds 1 --fast --fir "$arm" --stop 150
done
train_arm fir --fir joint
train_arm fir-dry --fir joint --dry
train_arm cascade --fir cascade
"$p" -m scripts.fase_a.ablate fir fir-dry
"$p" -m scripts.fase_a.stats input v9 vi rts dry fir fir-dry cascade fir-off fir-dry-off
CUDA_VISIBLE_DEVICES="" taskset -c 7 "$p" -m scripts.fase_a.export timing rts dry fir fir-dry cascade
"$p" -m scripts.fase_a.verify
