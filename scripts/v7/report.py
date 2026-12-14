"""Build full-stream paired results and keep the GPU screen separate."""
import csv
import json
import sys

import numpy as np
from common import write
from measure import root, metrics, summarize
from results import aggregate
from v4.stats import paired


def read(path):
    return list(map(json.loads, path.open()))


def screen():
    folder = root / "screen"
    keys = {(r["group"], r["file"]) for r in read(folder / "medium-mix-64.jsonl")}
    assert len(keys) == 130
    for name in ("medium", "medium-div2", "small", "vi"):
        rows = [r for r in read(metrics / (name + ".jsonl")) if (r["group"], r["file"]) in keys]
        summarize(name, rows, folder)
    summaries = []
    for path in sorted(folder.glob("*.summary.json")):
        r = json.loads(path.read_text())
        rows = read(folder / (r["name"] + ".jsonl"))
        assert len(rows) == len(keys) and {(v["group"], v["file"]) for v in rows} == keys
        summaries.append(r)
    with (folder / "summary.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=sorted(set().union(*summaries)))
        writer.writeheader()
        writer.writerows(summaries)
    write(folder / "paired.json", paired(folder, "medium-mix-192", "medium-teacher-192",
                                         include_teacher=False))


def training():
    records = read(root / "work/train.log") + read(root / "work/edge.log")
    rows = []
    for recipe, stop in (("mix", 640), ("teacher", 192), ("edge", 192)):
        steps = {r["step"]: r for r in records if r["recipe"] == recipe}
        assert sorted(steps) == list(range(1, stop+1))
        for end in range(64, stop+1, 64):
            block = [steps[i] for i in range(end-63, end+1)]
            means = {k: float(np.mean([r[k] for r in block])) for k in ("loss", "nmse", "norm", "seconds")}
            rows.append(dict(recipe=recipe, end=end, lr=steps[end]["lr"],
                             peak_bytes=steps[end]["bytes"], **means))
    with (root / "training.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def clean(summary):
    rows = []
    for model in summary:
        name = model["name"]
        for r in read(metrics / (name + ".jsonl")):
            if r.get("case") != "clean_only":
                continue
            gain = 20 * np.log10(max(r["out_rms"], 1e-12) / r["ref_rms"])
            rows.append(dict(name=name, file=r["file"], gain_db=gain,
                             rms_error=r["err"], peak=r["peak"]))
    assert len(rows) == 12 * len(summary)
    with (metrics / "clean.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    training()
    screen()
    clean(aggregate(["medium-div2", *sys.argv[1:]], ("small", "medium", "medium-div2", "vi")))
