source scripts/v6/env.sh
export B="$HOME/artifacts/student-v8" NINE="$HOME/artifacts/student-v9"
export V="$HOME/artifacts/${STUDENT_V11_OUT:-student-v11}"
[[ "$V" =~ ^$HOME/artifacts/student-v11(-[a-zA-Z0-9_]+)?$ ]] || exit 1
mkdir -p "$V"/{work,metrics,audio,targets}
