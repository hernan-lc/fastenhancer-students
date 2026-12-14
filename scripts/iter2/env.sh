# Source from repository root
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export FASE_A_DIR="${FASE_A_DIR:-$HOME/artifacts/iter2}"
export ITER_CACHE="${ITER_CACHE:-/dev/shm/astra-voz-iter2}"
a="$FASE_A_DIR"
c="$ITER_CACHE"
p="$HOME/nnnoiseless-train-venv/bin/python"
v="$HOME/repos/voice-isolator/.venv/bin/python"
