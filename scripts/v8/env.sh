source scripts/v6/env.sh
export V="$HOME/artifacts/${STUDENT_V8_OUT:-student-v8}"
[[ "${STUDENT_V8_OUT:-student-v8}" =~ ^student-v8(-[a-zA-Z0-9_]+)?$ ]] || exit 1
