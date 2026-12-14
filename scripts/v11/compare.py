"""Paired target effects and size by target interaction on shared dev clips."""
import csv
import json
import sys

import numpy as np
from common import write
from measure import metrics, root
from scripts.v4.stats import paired


def contrast(x):
    boot = np.random.default_rng(481).choice(x, (5000, len(x))).mean(1)
    return dict(n=len(x), delta=x.mean(), ci95=np.percentile(boot, [2.5, 97.5]).tolist())


def series(name):
    clips = list(map(json.loads, (metrics/(name+".jsonl")).open()))
    with (metrics/(name+".regions.csv")).open() as f:
        windows = list(csv.DictReader(f))
    return {
        "dry": {r["file"]: r["dry"] for r in clips if r["group"] == "mt"},
        **{key+"_"+unit: {r["file"]: float(r[unit]) for r in windows if r["window"] == key}
           for key in ("first", "late", "mt_first", "mt_late") for unit in ("rms", "power")}
    }


def difference(*arms):
    values = list(map(series, arms))
    results = {}
    for key in values[0]:
        files = sorted(values[0][key])
        assert all(sorted(v[key]) == files for v in values)
        a = np.array([[v[key][f] for f in files] for v in values])
        diff = a[0]-a[1]
        if len(a) == 4:
            diff -= a[2]-a[3]
        results[key] = contrast(diff)
    return results


if __name__ == "__main__":
    m0, m1, s1, s0 = sys.argv[1:]
    pairs = [(m1, m0), (s1, s0), (m1, s1), (m0, s0), (s1, "small"), (s0, "small")]
    stats = {a+"__"+b: paired(metrics, a, b) for a, b in pairs}
    write(metrics/"controls.json", stats)
    pairs += [(a, b) for a in sys.argv[1:] for b in ("medium-context-head-128", "vi")]
    result = {a+"__"+b: difference(a, b) for a, b in pairs}
    result["interaction"] = difference(m1, m0, s1, s0)
    result["response"] = difference(m1, "medium-context-head-128", s1, "small")
    write(metrics/"effects.json", result)
    costs = {}
    for name in sys.argv[1:]:
        label = name.split("-992")[0]
        path = root/"work"/(("dry85" if label == "medium-dry85" else label)+".log")
        steps = {r["step"]: r for r in map(json.loads, path.open())}
        assert sorted(steps) == list(range(1, 993))
        seconds = sum(r["seconds"] for r in steps.values())
        costs[name] = dict(seconds=seconds, examples_per_second=15872/seconds,
                           peak_bytes=max(r["bytes"] for r in steps.values()))
    write(metrics/"training.json", costs)
