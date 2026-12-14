unset STUDENT_V4_OUT
export PATH="$HOME/nnnoiseless-train-venv/bin:$PATH"
export PYTHONPATH=.:scripts/v5:scripts:scripts/v3:scripts/v4 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export STUDENT_V5_OUT="${STUDENT_V5_OUT:-student-v5}"
[[ "$STUDENT_V5_OUT" =~ ^student-v5(-[a-zA-Z0-9_-]+)?$ ]] || exit 1
O="$HOME/artifacts/$STUDENT_V5_OUT"
