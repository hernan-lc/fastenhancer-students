"""File-level metrics and paired intervals with identical keys in both arms."""
import csv
import json
import sys

import numpy as np
from common import write
from controls import controls
from measure import dataset, metrics
from v4.stats import paired


def table(name, rows):
    with (metrics/name).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=sorted(set().union(*rows)))
        writer.writeheader()
        writer.writerows(rows)


def read(name, suffix):
    return json.loads((metrics/(name+"."+suffix+".json")).read_text())


def analyze(name, expected):
    row = read(name, "summary")
    clips = list(map(json.loads, (metrics/(name+".jsonl")).open()))
    keys = {(r["group"], r["file"]) for r in clips}
    assert keys == expected and len(keys) == len(clips)
    assert row["nonfinite"] == row["silence_peak"] == 0
    assert row["mt_dry_n"] == 72 and row["p232_si_n"] == 393
    common = [r for r in clips if r["group"] != "teacher"]
    row.update(common_peak=max(r["peak"] for r in common), common_over=sum(r["over"] for r in common))
    clean = [dict(name=name, file=r["file"], err=r["err"],
                  gain=20*np.log10(max(1e-12, r["out_rms"])/r["ref_rms"]))
             for r in common if r.get("case") == "clean_only"]
    assert len(clean) == 12
    row.update(clean_min=min(r["gain"] for r in clean), below6=sum(r["gain"] < -6 for r in clean))
    if name != "vi":
        cpu = read(name, "cpu")
        assert cpu["reset"] and cpu["silence"] and len(cpu["parity"]) == 65
        for k in ("hop", "delay", "cache_bytes", "deployed_params", "onnx_bytes", "max_abs",
                  "max_rms", "strict_parity"):
            row[k] = cpu[k]
    if (metrics/(name+".timing.json")).exists():
        timing = read(name, "timing")
        row.update(rtf=timing["median"], p95=timing["p95"], xrt=1/timing["median"])
    with (metrics/(name+".regions.csv")).open() as f:
        windows = list(csv.DictReader(f))
    values = {}
    for k in ("pre", "first", "late", "official", "mt_first", "mt_late"):
        subset = [r for r in windows if r["window"] == k]
        values[k] = {r["file"]: float(r["rms"]) for r in subset}
        assert len(subset) == len(values[k]) and (k.startswith("mt") or len(subset) == 12)
        x = np.array(list(values[k].values()))
        row[k] = x.mean()
        row[k+"_median"] = np.median(x)
        row[k+"_power"] = np.mean(x**2)
        row[k+"_n"] = len(x)
    assert abs(row["official"] - row["pause_mix_pause_rms"]) < 1e-7
    return row, clean, values


def intervals(a, b):
    rng = np.random.default_rng(481)
    for k in a:
        assert a[k].keys() == b[k].keys()
        x = np.array([a[k][f]-b[k][f] for f in sorted(a[k])])
        boot = rng.choice(x, (5000, len(x))).mean(1)
        yield k, dict(n=len(x), delta=x.mean(), ci95=np.percentile(boot, [2.5, 97.5]).tolist(),
                      wins=int((x < 0).sum()))


if __name__ == "__main__":
    models = [*controls, "vi", *sys.argv[1:]]
    expected = {(r["group"], r["file"]) for r in dataset()}
    rows, clean, windows, comparisons = [], [], {}, {}
    for name in models:
        subset = {k for k in expected if name != "vi" or k[0] != "teacher"}
        row, gains, windows[name] = analyze(name, subset)
        rows.append(row)
        clean.extend(gains)
        print(*(round(row[k], 6) if isinstance(row[k], float) else row[k] for k in
                ("name", "p232_si", "si_p5", "mt_si", "mt_dry", "noise_only_err", "official",
                 "clean_only_err", "clean_min", "over", "pre", "first", "late", "mt_first", "mt_late")))
    for name in sys.argv[1:]:
        for ref in (controls[-1], "vi"):
            stats = paired(metrics, name, ref, include_teacher=ref != "vi")
            stats.update(intervals(windows[name], windows[ref]))
            comparisons[name+"__"+ref] = stats
    table("summary.csv", rows)
    table("clean.csv", clean)
    write(metrics/"paired.json", comparisons)
