"""Lock a dev-only ranking before evaluating new weights."""

import csv
import json
import math

from common import a, write

weights = {
    "p232_si": 0.5,
    "si_p5": 0.12,
    "mt_si": 0.12,
    "mt_early": 0.10,
    "mt_dry": 0.15,
    "teacher_si": 0.06,
}
errors = {"clean_only_err": 0.65, "noise_only_err": 0.10, "pause_mix_pause_rms": 0.06}


def score(r, b):
    return sum(v * (r[k] - b[k]) for k, v in weights.items()) + sum(
        v * 20 * math.log10(b[k] / max(r[k], 1e-9)) for k, v in errors.items()
    )


def rank():
    rows = []
    chosen = {}
    for size in ["tiny", "base", "small"]:
        ref = size + ("-pub" if size == "small" else "-v2")
        root = a / "metrics"
        baseline = json.loads((root / f"{ref}.summary.json").read_text())
        candidates = []
        for p in sorted(root.glob(f"{size}-*.summary.json")):
            r = json.loads(p.read_text())
            cpu = json.loads((root / (r["name"] + ".cpu.json")).read_text())
            parity = cpu.pop("parity")
            cpu.pop("rtfs")
            r.update(cpu)
            r["max_abs"] = max(v["max_abs"] for v in parity.values())
            r["score"] = score(r, baseline)
            r["eligible"] = (
                r["silence_peak"] == 0
                and not r["nonfinite"]
                and r["max_abs"] < 1e-4
                and r["xrt"] > 3
                and r["peak"] < 1.25
                and max(v["peak"] for k, v in parity.items() if "silence" in k) == 0
            )
            rows.append(r)
            if r["eligible"]:
                candidates.append(r)
        chosen[size] = max(candidates, key=lambda r: r["score"])
    with (root / "summary.csv").open("w") as f:
        writer = csv.DictWriter(
            f, fieldnames=sorted(set().union(*(r.keys() for r in rows)))
        )
        writer.writeheader()
        writer.writerows(rows)
    write(
        root / "selection.json",
        {"weights": weights, "errors": errors, "chosen": chosen},
    )
    return chosen


if __name__ == "__main__":
    for k, r in rank().items():
        print(k, r["name"], r["score"])
