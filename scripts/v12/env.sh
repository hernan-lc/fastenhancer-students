source scripts/v6/env.sh
export B="$HOME/artifacts/student-v8" NINE="$HOME/artifacts/student-v9"
export PREV="$HOME/artifacts/student-v11"
export V="$HOME/artifacts/${STUDENT_V12_OUT:-student-v12}"
[[ "$V" =~ ^$HOME/artifacts/student-v12(-[a-zA-Z0-9_]+)?$ ]] || exit 1
mkdir -p "$V"/{work,metrics,audio}
export PYTHONPATH="$PYTHONPATH:scripts/v10"
