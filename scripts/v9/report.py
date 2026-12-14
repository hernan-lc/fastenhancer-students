"""Reuse identical v8 scores and paired resampling for all controls."""
import csv
import json
import sys

import numpy as np
from common import write
from measure import root, metrics, summarize
from results import aggregate
from v4.stats import paired
from scripts.v8.report import clean, diagnostic, paired_csv, read


def table(path, rows):
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=sorted(set().union(*rows)))
        writer.writeheader()
        writer.writerows(rows)


def training():
    rows = []
    for recipe in ("balanced", "spec", "peaks", "reset", "head"):
        steps = {r["step"]: r for r in read(root / f"work/{recipe}.log")}
        assert max(steps) % 32 == 0
        for end in range(32, max(steps)+1, 32):
            block = [steps[i] for i in range(end-31, end+1)]
            means = {k: float(np.mean([r[k] for r in block])) for k in ("loss", "nmse", "norm", "seconds")}
            rows.append(dict(recipe=recipe, end=end, lr=steps[end]["lr"],
                             peak_bytes=steps[end]["bytes"], examples_s=16/means["seconds"], **means))
    table(root / "training.csv", rows)


def screen():
    folder = root / "screen"
    keys = {(r["group"], r["file"]) for r in read(folder / "medium-balanced-128.jsonl")}
    assert len(keys) == 178
    for name in ("medium-spec-128", "medium-guard-64", "medium-blend-9-pad", "small", "vi"):
        rows = [r for r in read(metrics / (name + ".jsonl")) if (r["group"], r["file"]) in keys]
        summarize("ref-" + name, rows, folder)
    results = []
    for p in sorted(folder.glob("*.summary.json")):
        s = json.loads(p.read_text())
        rows = read(folder / (s["name"] + ".jsonl"))
        assert len(rows) == len(keys) and {(v["group"], v["file"]) for v in rows} == keys
        gains = [20*np.log10(max(r["out_rms"], 1e-12)/r["ref_rms"])
                 for r in rows if r.get("case") == "clean_only"]
        s.update(clean_min_gain_db=min(gains), clean_below_minus6=sum(g < -6 for g in gains))
        results.append(s)
        print(*(round(s[k], 6) if isinstance(s[k], float) else s[k] for k in
                ("name", "p232_si", "mt_si", "mt_early", "mt_dry", "noise_only_err",
                 "pause_mix_pause_rms", "clean_only_err", "clean_min_gain_db", "over")))
    table(folder / "summary.csv", results)
    if (folder / "medium-reset-128.jsonl").exists():
        write(folder / "context-paired.json", paired(folder, "medium-balanced-128",
                                                     "medium-reset-128", include_teacher=False))


if __name__ == "__main__":
    screen()
    if len(sys.argv) > 1:
        training()
        controls = ["medium-div2", "medium-blend-9-pad", "medium-spec-128", "medium-guard-64"]
        results = aggregate(controls + sys.argv[1:], ["small", "medium", *controls, "vi"])
        write(metrics / "technical.json", {
            r["name"]: dict(strict_parity=r["strict_parity"], clipped_samples=r["over"],
                            eligible=r["strict_parity"] and r["over"] == 0)
            for r in results if r["name"] != "vi"
        })
        paired_csv()
        clean(results)
        diagnostic([r["name"] for r in results])
