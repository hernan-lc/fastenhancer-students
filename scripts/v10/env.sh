source scripts/v6/env.sh
export B="$HOME/artifacts/student-v8" NINE="$HOME/artifacts/student-v9"
export V="$HOME/artifacts/${STUDENT_V10_OUT:-student-v10}"
[[ "$V" =~ ^$HOME/artifacts/student-v10(-[a-zA-Z0-9_]+)?$ ]] || exit 1
mkdir -p "$V"/{work,metrics,audio,screen}
