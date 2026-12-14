source scripts/v6/env.sh
[[ "${STUDENT_V9_OUT:-student-v9}" =~ ^student-v9(-[a-zA-Z0-9_]+)?$ ]] || exit 1
export V="$HOME/artifacts/${STUDENT_V9_OUT:-student-v9}"
export B="$HOME/artifacts/student-v8"
mkdir -p "$V"/{work,metrics,screen}
mkdir -p "$V/audio"
