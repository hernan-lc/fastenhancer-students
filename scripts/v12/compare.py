"""Estimate changes from own initialization and paired differences of changes."""
import json
import os
from pathlib import Path

import numpy as np
from common import write
from measure import root, metrics, dataset
from scripts.v4.stats import paired
from scripts.v11.compare import difference, series
from scripts.v10.report import analyze, table, intervals

speech = "medium-context-head-128"
arms = {"small-direct-992": "small", "medium-direct-992": speech, "large-direct-992": "large"}


def response(a, b):
    dry, start = series(a)["dry"], series(b)["dry"]
    assert dry.keys() == start.keys() and len(dry) == 72
    files = sorted(dry)
    x = np.array([dry[f]-start[f] for f in files])
    loo = (x.sum()-x)/(len(x)-1)
    return dict(wins=int((x > 0).sum()), median=float(np.median(x)),
                worst=files[x.argmin()], best=files[x.argmax()],
                leave_one_out=[loo.min(), loo.max()])


def compare():
    expected = {(r["group"], r["file"]) for r in dataset()}
    rows, clean, windows, stats, effects = [], [], {}, {}, {}
    for name in dict.fromkeys([*arms.values(), "vi", *arms]):
        subset = {k for k in expected if name != "vi" or k[0] != "teacher"}
        row, gains, windows[name] = analyze(name, subset)
        assert row["mt_first_n"] == 15 and row["mt_late_n"] == 17
        rows.append(row)
        clean.extend(gains)
    table("summary.csv", rows)
    table("clean.csv", clean)
    for name in ["large", *arms]:
        refs = [speech, "vi", arms.get(name, speech)]
        if name == "medium-direct-1984":
            refs.append("medium-direct-992")
        for ref in dict.fromkeys(refs):
            s = paired(metrics, name, ref, include_teacher=ref != "vi")
            s.update(intervals(windows[name], windows[ref]))
            stats[name+"__"+ref] = s
        if name in arms:
            effects[name] = difference(name, arms[name])
            effects[name]["dry"].update(response(name, arms[name]))
            for other in arms:
                if other == name:
                    break
                effects[name+"__"+other] = difference(name, arms[name], other, arms[other])
    write(metrics/"paired.json", stats)
    write(metrics/"effects.json", effects)
    costs = json.loads((Path(os.environ["PREV"])/"metrics/training.json").read_text())
    for name, log in [("large-direct-992", "train8"), ("medium-direct-1984", "extra")]:
        if name not in arms:
            continue
        steps = {r["step"]: r for r in map(json.loads, (root/f"work/{log}.jsonl").open())}
        end = int(name.split("-")[-1])
        assert sorted(steps) == list(range(end-991, end+1))
        seconds = sum(r["seconds"] for r in steps.values())
        costs[name] = dict(seconds=seconds, examples_per_second=15872/seconds,
                           peak_bytes=max(r["bytes"] for r in steps.values()),
                           reserved_bytes=max(r["reserved"] for r in steps.values()))
    write(metrics/"training.json", {k: costs[k] for k in arms})


if __name__ == "__main__":
    if (metrics/"medium-direct-1984.regions.csv").exists():
        arms["medium-direct-1984"] = speech
    compare()
