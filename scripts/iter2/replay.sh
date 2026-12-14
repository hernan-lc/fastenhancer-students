#!/usr/bin/env bash
# Run from the repository (or the unmodified source copy in the artifact)
# with fresh paths, ~8 GB of temporary storage, and the two original environments.
set -euo pipefail
export FASE_A_DIR="${1:?fresh artifact directory}" ITER_CACHE="${2:?fresh scratch directory}"
source scripts/iter2/env.sh
mkdir "$a" "$c"
"$p" -m scripts.iter2.bank prepare
for tag in input mix90 v9 rts; do
    "$p" -m scripts.iter2.bank "$tag" > "$a/$tag.log"
done
"$v" -m scripts.iter_final.teacher "$p" > "$a/teacher.log"
bash scripts/iter2/vi.sh
"$p" -m scripts.iter2.package audit
"$p" -m scripts.iter2.check
train_arm() {
    "$p" -m scripts.iter2.train "$@" > "$c/$1.log"
}
train_arm control --weight 0
train_arm nivel08 --weight .08
train_arm nivel24 --weight .24
train_arm rts280 --weight 0 --rt 280
train_arm fija08 --weight .08 --freeze-bn
"$p" -m scripts.iter2.screen mix90 fija08 nivel08 nivel24
train_arm ajuste --steps 1000 --every 250 --warm 50 --weight .16 --anchor .032
"$p" -m scripts.iter2.screen ajuste mix90,ajuste,75
SCREEN_BATCH=2 "$p" -m scripts.iter2.screen mix90,ajuste,65 v9,ajuste,85 v9,ajuste,80
SCREEN_BATCH=2 "$p" -m scripts.iter2.screen mix90,ajuste,80 v9,mix90-ajuste-80,94 \
    v9,mix90-ajuste-80,92 v9,mix90-ajuste-75,94
train_arm recorrido --init v9 --steps 10000 --lr .0002 --warm 500 --every 500 --weight .16 --anchor .032
"$p" -m scripts.iter2.screen recorrido v9,recorrido,90 mix90,recorrido,75
cp "$c/v9-mix90-ajuste-80-92.pth" "$c/voz.pth"
bash scripts/iter2/finalist.sh voz
cp "$c/v9-mix90-ajuste-75-94.pth" "$c/equilibrio.pth"
bash scripts/iter2/finalist.sh equilibrio
cp "$c/v9-recorrido-90.pth" "$c/sala90.pth"
bash scripts/iter2/finalist.sh sala90
cp "$c/mix90-recorrido-75.pth" "$c/sala75.pth"
bash scripts/iter2/finalist.sh sala75
export CUDA_VISIBLE_DEVICES=""
taskset -c 7 "$p" -m scripts.iter2.export timing equilibrio voz
cp "$a/timing.json" "$c/timing-first.json"
taskset -c 7 "$p" -c 'from scripts.iter2.export import export; export.timing(["sala75","sala90"])'
"$p" - <<'PYCODE'
import json
from scripts.iter2.bank import bank, OUT
t = json.loads((bank.CACHE/"timing-first.json").read_text())
t.update(json.loads((OUT/"timing.json").read_text()))
bank.write(OUT/"timing.json", t)
PYCODE
"$p" -m scripts.iter2.results sala75 sala90 equilibrio voz
"$p" -m scripts.iter2.plots
"$p" -m scripts.iter2.report > "$a/INFORME.md"
"$p" -m scripts.iter2.verify > "$a/verify.log"
"$p" -m scripts.iter2.package seal
"$p" -m scripts.iter2.clean
