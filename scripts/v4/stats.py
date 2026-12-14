"""Paired, clip-level bootstrap. Quantiles are computed separately per arm."""

import csv, json
import numpy as np
from pairs import out


def paired(root, name, baseline, *, include_teacher=True):
    def load(n):
        return {
            (r["group"], r["file"]): r
            for r in map(json.loads, (root / (n + ".jsonl")).open())
            if include_teacher or r["group"] != "teacher"
        }

    a, b = load(name), load(baseline)
    assert a.keys() == b.keys()
    rng = np.random.default_rng(481)
    result = {}
    for group, col in [
        ("p232", "si"),
        ("p232", "p5"),
        ("p232", "err"),
        ("mt", "si"),
        ("mt", "early"),
        ("mt", "dry"),
        ("mt", "err"),
        ("teacher", "si"),
        ("teacher", "err"),
        ("clean_only", "err"),
        ("noise_only", "err"),
        ("pause_mix", "pause_rms"),
        ("pause_mix", "err"),
    ]:
        if not include_teacher and group == "teacher":
            continue
        key = "si" if col == "p5" else col
        x, y = np.array(
            [
                (r[key], b[k][key])
                for k, r in a.items()
                if group == r.get("case", r["group"]) and key in r
            ]
        ).T
        idx = rng.integers(len(x), size=(5000, len(x)))
        if col == "p5":
            delta = np.percentile(x, 5) - np.percentile(y, 5)
            boot = np.percentile(x[idx], 5, axis=1) - np.percentile(y[idx], 5, axis=1)
        else:
            delta = (x - y).mean()
            boot = (x - y)[idx].mean(1)
        row = dict(
            n=len(x), delta=float(delta), ci95=np.percentile(boot, [2.5, 97.5]).tolist()
        )
        if col != "p5":
            row["wins"] = int(np.sum(x > y if col in ("si", "early", "dry") else x < y))
        result[group + "_" + col] = row
    return result


def summarize(root, screen):
    rows = []
    pairs = {}
    for p in sorted(root.glob("*.summary.json")):
        row = json.loads(p.read_text())
        n = row["name"]
        size = n.split("-")[0]
        assert sum(1 for _ in (root / (n + ".jsonl")).open()) == (
            210 if screen else 1017
        )
        cpu = root / (n + ".cpu.json")
        if cpu.exists():
            m = json.loads(cpu.read_text())
            m.pop("rtfs")
            parity = m.pop("parity")
            assert len(parity) == 65
            m["max_abs"] = max(r["max_abs"] for r in parity.values())
            row.update(m)
        rows.append(row)
        for tag in (["pub", "v3"] if size == "small" else ["v2", "v3"]):
            ref = size + "-" + tag
            if ref != n:
                pairs[n + "__" + ref] = paired(root, n, ref)
        if "-mask-" in n and "-v2-" in n:
            ref = n.replace("-mask-", "-copy-")
            pairs[n + "__" + ref] = paired(root, n, ref)
    with (root / "summary.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=sorted(set().union(*rows)))
        w.writeheader()
        w.writerows(rows)
    (root / "paired.json").write_text(json.dumps(pairs, indent=2, allow_nan=False))


if __name__ == "__main__":
    summarize(out / "screen/metrics", True)
    summarize(out / "metrics", False)
