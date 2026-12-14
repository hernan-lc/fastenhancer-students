export PATH="$HOME/nnnoiseless-train-venv/bin:$PATH"
export PYTHONPATH=.:scripts:scripts/v3:scripts/v6:scripts/v4 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export V="$HOME/artifacts/${STUDENT_V6_OUT:-student-v6}"
[[ "${STUDENT_V6_OUT:-student-v6}" =~ ^student-v6(-[a-zA-Z0-9_]+)?$ ]] || exit 1
