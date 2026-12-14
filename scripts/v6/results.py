"""Compare only like-for-like populations, including the common 505 clips."""
import csv
import json

import numpy as np
from common import write
from measure import dataset, root, metrics
from v4.stats import paired

names = ["tiny", "base", "small", "medium", "large"]
variants = ["medium-div8", "medium-div2"]


def key(r):
    return r["group"], r["file"]


def aggregate(variants=variants, references=("small", "medium", "large", "vi")):
    rows = []
    expected = {key(r) for r in dataset()}
    common = {k for k in expected if k[0] != "teacher"}
    assert len(common) == 505
    for name in names + variants + ["vi"]:
        clips = list(map(json.loads, (metrics / (name + ".jsonl")).open()))
        actual = {key(r) for r in clips}
        assert len(actual) == len(clips)
        assert actual == (common if name == "vi" else expected)
        row = json.loads((metrics / (name + ".summary.json")).read_text())
        assert row["nonfinite"] == row["silence_peak"] == 0
        subset = [r for r in clips if key(r) in common]
        row.update(common_peak=max(r["peak"] for r in subset),
                   common_over=sum(r["over"] for r in subset),
                   common_samples=sum(r["samples"] for r in subset))
        clean = [r for r in subset if r.get("case") == "clean_only"]
        gains = [20*np.log10(max(1e-12, r["out_rms"])/r["ref_rms"]) for r in clean]
        row.update(clean_below_minus6=sum(int(g < -6) for g in gains),
                   clean_min_gain_db=float(min(gains)))
        if name != "vi":
            cpu = json.loads((metrics / (name + ".cpu.json")).read_text())
            strict = cpu["max_abs"] < 1e-3 and cpu["max_rms"] < 1e-5
            assert cpu.get("strict_parity", strict) == strict
            if "strict_parity" not in cpu:
                cpu["strict_parity"] = strict
                write(metrics / (name + ".cpu.json"), cpu)
            timing = json.loads((metrics / (name + ".timing.json")).read_text())
            for k in ("hop", "delay", "cache_bytes", "ort_rss_delta_bytes",
                      "deployed_params", "onnx_bytes", "pth_bytes", "max_abs", "max_rms", "strict_parity"):
                row[k] = cpu[k]
            row.update(rtf=timing["median"], rtf_p95=timing["p95"], xrt=1/timing["median"])
            assert cpu["reset"] and cpu["silence"] and len(cpu["parity"]) == 65
        rows.append(row)
    with (metrics / "summary.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=sorted(set().union(*rows)))
        writer.writeheader()
        writer.writerows(rows)
    pairs = {}
    for i, name in enumerate(names):
        refs = ["vi"] + names[max(0, i-1):i]
        if name == "large":
            refs.append("small")
        for ref in refs:
            pairs[f"{name}__{ref}"] = paired(metrics, name, ref, include_teacher=ref != "vi")
    for name in variants:
        for ref in references:
            if ref == name:
                continue
            pairs[f"{name}__{ref}"] = paired(metrics, name, ref, include_teacher=ref != "vi")
    write(metrics / "paired.json", pairs)
    return rows


if __name__ == "__main__":
    for r in aggregate():
        print(*(r.get(k) for k in ("name", "p232_si", "si_p5", "mt_si", "mt_early",
              "mt_dry", "noise_only_err", "pause_mix_pause_rms", "clean_only_err",
              "clean_below_minus6", "common_peak", "peak", "over", "rtf")))
