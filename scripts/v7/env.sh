source scripts/v6/env.sh
export V="$HOME/artifacts/${STUDENT_V7_OUT:-student-v7}"
[[ "${STUDENT_V7_OUT:-student-v7}" =~ ^student-v7(-[a-zA-Z0-9_]+)?$ ]] || exit 1
