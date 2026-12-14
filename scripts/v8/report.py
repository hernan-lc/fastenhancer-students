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
    keys = {(r["group"], r["file"]) for r in read(folder / "medium-wave-384.jsonl")}
    assert len(keys) == 178
    for name in ("medium", "medium-div2", "small", "medium-blend-9-pad", "vi"):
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
    write(folder / "paired.json", paired(folder, "medium-spec-384", "medium-wave-384",
                                         include_teacher=False))


def training():
    records = read(root / "work/train.log") + read(root / "work/guard.log")
    rows = []
    for recipe, stop in (("wave", 384), ("spec", 1984), ("guard", 448)):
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
                             input_rms=r["ref_rms"], output_rms=r["out_rms"],
                             rms_error=r["err"], peak=r["peak"]))
    assert len(rows) == 12 * len(summary)
    with (metrics / "clean.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def paired_csv():
    pairs = json.loads((metrics / "paired.json").read_text())
    with (metrics / "paired.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "reference", "metric", "n", "delta", "low95", "high95", "wins"])
        for comparison, values in pairs.items():
            for key, r in values.items():
                writer.writerow([*comparison.split("__"), key, r["n"], r["delta"],
                                 *r["ci95"], r.get("wins", "")])


def diagnostic(names):
    with (metrics / "snr.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["name", "snr_db", "n", "preserve", "early", "dry"])
        for name in names:
            rows = [r for r in read(metrics / (name + ".jsonl")) if r["group"] == "mt"]
            groups = {}
            for r in rows:
                snr = int(r["file"].split("_snr")[1].split(".")[0])
                groups.setdefault(snr, []).append(r)
            for snr, group in sorted(groups.items()):
                means = [np.mean([r[k] for r in group]) for k in ("si", "early", "dry")]
                writer.writerow([name, snr, len(group), *means])


if __name__ == "__main__":
    training()
    screen()
    controls = ["medium-div2", "medium-blend-9-pad"]
    refs = ["small", "medium", *controls, "vi", "medium-wave-384"]
    results = aggregate(controls + sys.argv[1:], refs)
    technical = {
        r["name"]: dict(strict_parity=r["strict_parity"], clipped_samples=r["over"],
                        eligible=r["strict_parity"] and r["over"] == 0)
        for r in results if r["name"] != "vi"
    }
    write(metrics / "technical.json", technical)
    paired_csv()
    clean(results)
    diagnostic([r["name"] for r in results])
