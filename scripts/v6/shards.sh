set -eu
source scripts/v6/env.sh
pids=()
for ((i=0;i<$2;i++)); do
    python scripts/v6/measure.py "$1" "$2" "$i" &
    pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done
python scripts/v6/measure.py "$1" "$2" -1
